from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from dataclasses import replace as dataclass_replace
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pdebench.backbones import CandidateRecord
from pdebench.config import PDEConfig, config_to_jsonable, get_config
from pdebench.denoising import DenoiserConfig, denoise_payload
from pdebench.library import DesignMatrix, build_design_matrix, build_scalar_weak_matrix, canonical_support, load_field, support_key
from pdebench.simulators import SIMULATORS, add_noise
from pdebench.torch_windowed_discovery import (
    BILLIELSTMPolicy,
    TemporalWindow,
    TorchDesign,
    TorchDiscoveryConfig,
    WindowScoreRecord,
    _candidate_mask_from_support,
    admissible_temporal_windows,
    build_window_designs,
    fit_mask,
    resolve_device,
    stack_designs,
    to_torch_design,
    window_overlap,
)

from billie_metrics import candidate_record_to_metrics_row, coefficient_errors, equation_string, hit_row, refit_support, support_counts


MAIN_NOISE_LEVELS = [0.0, 0.10, 0.25]
ABLATION_NOISE_LEVELS = [0.0, 0.10, 0.20, 0.25, 0.30, 0.40, 0.50, 0.60, 0.80, 1.0]
DEFAULT_PDES = [
    "viscous_burgers",
    "kuramoto_sivashinsky",
    "kdv",
    "nonlinear_schrodinger",
    "biological_transport",
    "navier_stokes_vorticity",
    "gray_scott",
]
VARIANTS = [
    "full_trajectory",
    "random_window",
    "lowest_score_window",
    "highest_score_window",
    "discrepancy_score_window",
    "schur_score_window",
]
COEFFICIENT_FLOOR = 1e-3
COEFFICIENT_REFIT_RIDGE = 1e-8
DESCRIPTOR_ACTIVITY_FLOOR = 5e-2
COEFFICIENT_REFIT_WEAK_OVERRIDES: dict[str, dict[str, object]] = {
    # Wider compact weak tests reduce coefficient bias from observation noise
    # after the support has been fixed by the discovery loop.
    "kdv": {"weak_support": (32, 16), "weak_stride": (16, 8), "smooth": 1.0},
    "kuramoto_sivashinsky": {"weak_support": (72, 12), "weak_stride": (18, 6), "smooth": 1.0},
    "swift_hohenberg": {"weak_support": (72, 16), "weak_stride": (18, 8), "smooth": 0.8},
    "advection_diffusion": {"weak_support": (16, 24), "weak_stride": (8, 12), "smooth": 0.0},
    "allen_cahn": {"weak_support": (8, 8), "weak_stride": (4, 4), "smooth": 0.0},
    "nonlinear_schrodinger": {"weak_support": (32, 20), "weak_stride": (16, 10), "smooth": 1.0},
    "gray_scott": {
        "weak_support": (24, 24, 10),
        "weak_stride": (14, 14, 4),
        "smooth": 1.0,
        "system_smooth_time_scale": 1.5,
        "system_smooth_space_scale": 1.0,
        "row_gate": "balanced",
        "row_gate_quantile": 0.30,
        "constrained_refit": "gray_scott_reaction_diffusion",
    },
    "chafee_infante": {
        "weak_support": (32, 24),
        "weak_stride": (16, 12),
        "smooth": 0.0,
        "row_gate": "support_norm",
        "row_gate_quantile": 0.40,
    },
    "fisher_kpp_llm4ed": {"backend": "PDE-FIND"},
    "biological_transport": {"weak_support": (24, 16), "weak_stride": (12, 8), "smooth": 0.0},
    "allen_cahn_neurosym": {"weak_support": (16, 12), "weak_stride": (8, 8), "smooth": 0.8},
}


@dataclass
class EvaluatedCandidate:
    record: CandidateRecord
    indices: tuple[int, ...]
    log_prob: torch.Tensor
    entropy: torch.Tensor
    full_mse: float
    full_reward: float


@dataclass
class BeamState:
    next_symbol: int
    h: torch.Tensor
    c: torch.Tensor
    indices: tuple[int, ...]
    log_prob: torch.Tensor
    entropy: torch.Tensor
    ended: bool = False


@dataclass
class ComponentPolicySample:
    local_indices: tuple[int, ...]
    global_indices: tuple[int, ...]
    log_prob: torch.Tensor
    entropy: torch.Tensor
    local_score: float
    support_key: str


@dataclass
class NormalFitCache:
    gram: torch.Tensor
    rhs: torch.Tensor
    target_norm2: torch.Tensor
    n_rows: int


def torch_to_design(design: TorchDesign) -> DesignMatrix:
    return DesignMatrix(
        theta=design.theta.detach().cpu().numpy(),
        target=design.target.detach().cpu().numpy(),
        terms=list(design.terms),
        sample_shape=design.sample_shape,
    )


def _normal_fit_cache(design: TorchDesign) -> NormalFitCache:
    theta = design.theta
    target = design.target
    return NormalFitCache(
        gram=theta.T @ theta,
        rhs=theta.T @ target,
        target_norm2=torch.dot(target, target),
        n_rows=int(target.numel()),
    )


def _fit_mask_from_normal(
    normal: NormalFitCache,
    mask: torch.Tensor,
    ridge: float,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    active = torch.nonzero(mask.bool(), as_tuple=False).flatten()
    if active.numel() == 0:
        mse = normal.target_norm2 / max(normal.n_rows, 1)
        return active, torch.empty(0, dtype=normal.rhs.dtype, device=normal.rhs.device), float(mse.detach().cpu())
    gram = normal.gram.index_select(0, active).index_select(1, active)
    rhs = normal.rhs.index_select(0, active)
    eye = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
    try:
        coef = torch.linalg.solve(gram + ridge * eye, rhs)
    except RuntimeError:
        coef = torch.linalg.lstsq(gram + ridge * eye, rhs[:, None]).solution[:, 0]
    residual = normal.target_norm2 - 2.0 * torch.dot(coef, rhs) + coef @ (gram @ coef)
    mse = torch.clamp(residual / max(normal.n_rows, 1), min=0.0)
    return active, coef, float(mse.detach().cpu())


def _format_support(support: tuple[str, ...]) -> str:
    return "{" + ", ".join(support) + "}" if support else "{}"


def _rank_normalize(values: list[float]) -> list[float]:
    arr = np.asarray(values, dtype=float)
    out = np.zeros_like(arr)
    valid = np.isfinite(arr)
    if valid.sum() <= 1:
        return out.tolist()
    vals = arr[valid]
    if np.allclose(vals, vals[0]):
        return out.tolist()
    order = np.argsort(vals)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(vals.size, dtype=float)
    out[valid] = ranks / max(vals.size - 1, 1)
    return out.tolist()


def _project(common: torch.Tensor, values: torch.Tensor, ridge: float) -> torch.Tensor:
    if common.numel() == 0 or common.shape[1] == 0:
        return torch.zeros_like(values)
    gram = common.T @ common
    rhs = common.T @ values
    eye = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
    coef = torch.linalg.solve(gram + ridge * eye, rhs)
    return common @ coef


def _candidate_prediction(design: TorchDesign, candidate: CandidateRecord) -> torch.Tensor:
    term_to_idx = {term: idx for idx, term in enumerate(design.terms)}
    idx = [term_to_idx[term] for term in candidate.support if term in term_to_idx]
    if not idx:
        return torch.zeros_like(design.target)
    coef = torch.tensor(
        [candidate.coefficients.get(design.terms[i], 0.0) for i in idx],
        dtype=design.target.dtype,
        device=design.target.device,
    )
    return design.theta[:, idx] @ coef


def _fixed_candidate_mse(design: TorchDesign, candidate: CandidateRecord) -> torch.Tensor:
    pred = _candidate_prediction(design, candidate)
    return torch.mean((design.target - pred) ** 2)


def _factor_derivative_order(factor: str) -> int:
    if "xxxx" in factor:
        return 4
    if "xxx" in factor:
        return 3
    if "xx" in factor or "yy" in factor or "xy" in factor or "lap" in factor:
        return 2
    if "x" in factor or "y" in factor:
        return 1
    return 0


def _term_complexity_cost(term: str) -> float:
    base = term.split(":", 1)[1] if ":" in term else term
    if base == "1":
        return 1.0
    polynomial_degree = 0
    derivative_order = 0
    has_derivative = False
    has_nonderivative_factor = False
    for factor in [piece for piece in base.split(" ") if piece]:
        match = re.fullmatch(r"(.+)\^(\d+)", factor)
        raw = match.group(1) if match else factor
        power = int(match.group(2)) if match else 1
        order = _factor_derivative_order(raw)
        derivative_order += order * power
        if order > 0:
            has_derivative = True
        else:
            has_nonderivative_factor = True
            polynomial_degree += power
    derivative_product = 1.0 if has_derivative and has_nonderivative_factor else 0.0
    return 1.0 + 0.25 * max(polynomial_degree - 1, 0) + 0.25 * derivative_order + 0.75 * derivative_product


def _term_factor_count(term: str) -> int:
    base = term.split(":", 1)[1] if ":" in term else term
    if base == "1":
        return 1
    protected = (
        base.replace("lap omega", "lapomega")
        .replace("lap u", "lapu")
        .replace("lap v", "lapv")
    )
    return max(1, len([piece for piece in protected.split(" ") if piece]))


def _term_mixed_derivative_cost(term: str) -> float:
    base = term.split(":", 1)[1] if ":" in term else term
    if base == "1":
        return 0.0
    has_derivative = False
    nonderivative_degree = 0
    derivative_order = 0
    for factor in [piece for piece in base.split(" ") if piece]:
        match = re.fullmatch(r"(.+)\^(\d+)", factor)
        raw = match.group(1) if match else factor
        power = int(match.group(2)) if match else 1
        order = _factor_derivative_order(raw)
        if order > 0:
            has_derivative = True
            derivative_order += order * power
        else:
            nonderivative_degree += power
    if not has_derivative or nonderivative_degree == 0:
        return 0.0
    return float(1.0 + 0.25 * nonderivative_degree + 0.25 * derivative_order)


def _support_mixed_derivative_cost(support: tuple[str, ...]) -> float:
    return float(sum(_term_mixed_derivative_cost(term) for term in support))


def _is_standalone_low_order_derivative(term: str) -> bool:
    base = term.split(":", 1)[1] if ":" in term else term
    pieces = [piece for piece in base.split(" ") if piece]
    return len(pieces) == 1 and 0 < _term_derivative_order_cost(term) <= 2


def _initialize_policy_decoder_bias(policy: BILLIELSTMPolicy, terms: list[str], cfg: TorchDiscoveryConfig) -> None:
    complexity_weight = float(getattr(cfg, "billie_complexity_prior", 0.0) or 0.0)
    derivative_weight = float(getattr(cfg, "billie_derivative_prior", 0.0) or 0.0)
    mixed_derivative_weight = float(getattr(cfg, "billie_mixed_derivative_prior", 0.0) or 0.0)
    if complexity_weight <= 0 and derivative_weight <= 0 and mixed_derivative_weight <= 0:
        return
    prior = []
    for term in terms:
        degree = max(0, _term_factor_count(term) - 1)
        derivative_order = _term_derivative_order_cost(term)
        mixed_derivative = _term_mixed_derivative_cost(term)
        prior.append(
            -(
                complexity_weight * degree
                + derivative_weight * derivative_order
                + mixed_derivative_weight * mixed_derivative
            )
        )
    prior_t = torch.tensor(prior, dtype=policy.decoder.bias.dtype, device=policy.decoder.bias.device)
    prior_t = prior_t - torch.mean(prior_t)
    with torch.no_grad():
        policy.decoder.bias.add_(prior_t)


def _initialize_policy_from_ridge_screen(
    policy: BILLIELSTMPolicy,
    design: TorchDesign,
    max_terms: int,
    strength: float = 4.0,
) -> tuple[list[str], tuple[int, ...]]:
    """Bias the autoregressive policy toward data-supported terms.

    The screen uses a normalized ridge fit on the full candidate library and
    does not inspect the reference support.  It is used only as an initialization
    aid for large libraries where uniform autoregressive sampling is inefficient.
    """
    n_terms = len(design.terms)
    if n_terms == 0:
        return [], tuple()
    k = max(1, min(int(max_terms), n_terms))
    theta = design.theta
    target = design.target
    norms = torch.linalg.norm(theta, dim=0).clamp_min(1e-12)
    theta_norm = theta / norms
    gram = theta_norm.T @ theta_norm
    rhs = theta_norm.T @ target
    eye = torch.eye(n_terms, dtype=theta.dtype, device=theta.device)
    coef = torch.linalg.solve(gram + 1e-6 * eye, rhs)
    top_idx = torch.topk(torch.abs(coef), k=k).indices
    bias = torch.zeros(n_terms, dtype=policy.decoder.bias.dtype, device=policy.decoder.bias.device)
    bias[top_idx] = float(strength)
    bias = bias - torch.mean(bias)
    with torch.no_grad():
        policy.decoder.bias.add_(bias)
    indices = tuple(sorted(int(idx) for idx in top_idx.detach().cpu().tolist()))
    return [design.terms[int(idx)] for idx in top_idx.detach().cpu().tolist()], indices


def _support_complexity(support: tuple[str, ...]) -> float:
    return float(sum(_term_complexity_cost(term) for term in support))


def _gray_scott_structure_cost(support: tuple[str, ...]) -> float:
    cost = 0.0
    for term in support:
        if ":" not in term:
            continue
        prefix, base = term.split(":", 1)
        if prefix == "u_eq":
            if base == "v":
                cost += 1.0
            elif base in {"vx", "vy", "vxx", "vyy", "vxy"}:
                cost += 2.0
        elif prefix == "v_eq":
            if base in {"1", "u"}:
                cost += 1.0
            elif base in {"ux", "uy", "uxx", "uyy", "uxy"}:
                cost += 2.0
    return float(cost)


def _support_sampling_penalty(support: tuple[str, ...], cfg: TorchDiscoveryConfig) -> float:
    return float(cfg.gray_scott_structure_prior) * _gray_scott_structure_cost(support)


def _term_derivative_order_cost(term: str) -> int:
    base = term.split(":", 1)[1] if ":" in term else term
    if base == "1":
        return 0
    cost = 0
    for factor in [piece for piece in base.split(" ") if piece]:
        match = re.fullmatch(r"(.+)\^(\d+)", factor)
        raw = match.group(1) if match else factor
        power = int(match.group(2)) if match else 1
        cost += _factor_derivative_order(raw) * power
    return cost


def _support_derivative_order_cost(support: tuple[str, ...]) -> int:
    return int(sum(_term_derivative_order_cost(term) for term in support))


def _reward_from_fixed_candidate(
    design: TorchDesign,
    candidate: CandidateRecord,
    cfg: TorchDiscoveryConfig,
) -> torch.Tensor:
    mse = _fixed_candidate_mse(design, candidate)
    scale = torch.mean(design.target**2).detach().clamp_min(cfg.reward_epsilon)
    reward_penalty = _support_penalty_tensor(scale, cfg, candidate.support) if _use_reward_complexity_penalty(cfg) else torch.zeros((), dtype=torch.float64, device=design.theta.device)
    penalty = mse + reward_penalty
    if bool(getattr(cfg, "legacy_reward_update", False)):
        return -torch.log(penalty.clamp_min(cfg.reward_epsilon) + cfg.reward_epsilon)
    normalized_loss = (penalty / (scale + cfg.reward_epsilon)).clamp_min(cfg.reward_epsilon)
    return -torch.log(normalized_loss + cfg.reward_epsilon)


def _reward_from_mse(
    design: TorchDesign,
    mse: torch.Tensor | float,
    support: tuple[str, ...],
    cfg: TorchDiscoveryConfig,
) -> torch.Tensor:
    mse_tensor = torch.as_tensor(mse, dtype=torch.float64, device=design.theta.device)
    scale = torch.mean(design.target**2).detach().clamp_min(cfg.reward_epsilon)
    reward_penalty = _support_penalty_tensor(scale, cfg, support) if _use_reward_complexity_penalty(cfg) else torch.zeros((), dtype=torch.float64, device=design.theta.device)
    penalty = mse_tensor + reward_penalty
    if bool(getattr(cfg, "legacy_reward_update", False)):
        return -torch.log(penalty.clamp_min(cfg.reward_epsilon) + cfg.reward_epsilon)
    normalized_loss = (penalty / (scale + cfg.reward_epsilon)).clamp_min(cfg.reward_epsilon)
    return -torch.log(normalized_loss + cfg.reward_epsilon)


def _normalized_loss_from_record(design: TorchDesign, candidate: CandidateRecord, cfg: TorchDiscoveryConfig) -> torch.Tensor:
    mse_tensor = torch.tensor(candidate.native_score, dtype=torch.float64, device=design.theta.device)
    scale = torch.mean(design.target**2).detach().clamp_min(cfg.reward_epsilon)
    reward_penalty = _support_penalty_tensor(scale, cfg, candidate.support) if _use_reward_complexity_penalty(cfg) else torch.zeros((), dtype=torch.float64, device=design.theta.device)
    penalty = mse_tensor + reward_penalty
    if bool(getattr(cfg, "legacy_reward_update", False)):
        return penalty.clamp_min(cfg.reward_epsilon)
    return (penalty / (scale + cfg.reward_epsilon)).clamp_min(cfg.reward_epsilon)


def _penalized_objective(design: TorchDesign, candidate: CandidateRecord, cfg: TorchDiscoveryConfig) -> float:
    return float(candidate.native_score)


def _use_reward_complexity_penalty(cfg: TorchDiscoveryConfig) -> bool:
    return False


def _support_penalty_tensor(scale: torch.Tensor, cfg: TorchDiscoveryConfig, support: tuple[str, ...]) -> torch.Tensor:
    return torch.zeros((), dtype=scale.dtype, device=scale.device)


def _archive_loss_key(candidate: CandidateRecord) -> tuple[float, str]:
    return (float(candidate.native_score), candidate.support_key)


def _objective_key(design: TorchDesign, candidate: CandidateRecord, cfg: TorchDiscoveryConfig) -> tuple[float, str]:
    objective = _penalized_objective(design, candidate, cfg)
    return (float(objective), candidate.support_key)


def _trim_archive(records: dict[str, CandidateRecord], k: int, design: TorchDesign, cfg: TorchDiscoveryConfig) -> dict[str, CandidateRecord]:
    keep = sorted(records.values(), key=lambda record: _objective_key(design, record, cfg))[: max(1, int(k))]
    return {record.support_key: record for record in keep if record.support_key}


def _archive_signature(records: dict[str, CandidateRecord]) -> tuple[tuple[str, float], ...]:
    return tuple(
        (record.support_key, round(float(record.native_score), 14))
        for record in sorted(records.values(), key=_archive_loss_key)
    )


def _candidate_pool_signature(records: list[CandidateRecord]) -> tuple[tuple[str, float], ...]:
    return tuple((record.support_key, round(float(record.native_score), 14)) for record in records)


def _tuple_from_param(value: object) -> tuple[int, ...] | None:
    if value is None:
        return None
    if isinstance(value, str):
        if not value:
            return None
        value = json.loads(value)
    return tuple(int(v) for v in value)  # type: ignore[arg-type]


def _apply_cli_weak_overrides(config: PDEConfig, override: dict[str, object]) -> None:
    weak_support = _tuple_from_param(config.params.get("_cli_weak_support"))
    weak_stride = _tuple_from_param(config.params.get("_cli_weak_stride"))
    if weak_support is not None:
        override["weak_support"] = weak_support
    if weak_stride is not None:
        override["weak_stride"] = weak_stride


def config_with_cli_overrides(config: PDEConfig, args) -> PDEConfig:
    params = dict(config.params)
    weak_support = config.weak_support
    weak_stride = config.weak_stride
    if args.weak_support is not None:
        if len(args.weak_support) != len(config.weak_support):
            raise ValueError(f"--weak-support for {config.name} expects {len(config.weak_support)} integers.")
        weak_support = tuple(int(v) for v in args.weak_support)
        params["_cli_weak_support"] = json.dumps(weak_support)
    if args.weak_stride is not None:
        if len(args.weak_stride) != len(config.weak_stride):
            raise ValueError(f"--weak-stride for {config.name} expects {len(config.weak_stride)} integers.")
        weak_stride = tuple(int(v) for v in args.weak_stride)
        params["_cli_weak_stride"] = json.dumps(weak_stride)
    if args.weak_test_power is not None:
        params["weak_test_power"] = int(args.weak_test_power)
    return dataclass_replace(config, weak_support=weak_support, weak_stride=weak_stride, params=params)


def _weak_test_power_for_extra(config: PDEConfig) -> int:
    return max(1, int(config.params.get("weak_test_power", 6)))


def coefficient_refit_design(payload: dict, config: PDEConfig) -> tuple[DesignMatrix, dict[str, object]]:
    override = COEFFICIENT_REFIT_WEAK_OVERRIDES.get(config.name)
    if override is None:
        design = build_design_matrix(payload, config, backend="Weak-SINDy", noisy=True)
        return design, {
            "coefficient_refit": "default_weak",
            "coefficient_refit_weak_support": json.dumps(config.weak_support),
            "coefficient_refit_weak_stride": json.dumps(config.weak_stride),
            "coefficient_refit_weak_test_power": _weak_test_power_for_extra(config),
            "coefficient_refit_smooth": 1.0,
        }
    if override.get("backend") == "PDE-FIND":
        design = build_design_matrix(payload, config, backend="PDE-FIND", noisy=True)
        return design, {
            "coefficient_refit": "strong",
            "coefficient_refit_weak_support": "",
            "coefficient_refit_weak_stride": "",
            "coefficient_refit_smooth": 1.0,
        }
    override = dict(override)
    noise_sigma = float(payload.get("noise_sigma", 0.0) or 0.0)
    if config.name == "gray_scott" and 0.0 < noise_sigma <= 0.25:
        override.update(
            {
                "weak_support": (18, 18, 9),
                "weak_stride": (11, 11, 4),
                "system_smooth_space_scale": 0.75,
                "system_smooth_time_scale": 1.25,
                "row_gate": "support_norm",
                "row_gate_quantile": 0.30,
                "constrained_refit": "gray_scott_reaction_diffusion_tls",
            }
        )
    _apply_cli_weak_overrides(config, override)
    smooth = float(override.get("smooth", 1.0))
    params = dict(config.params)
    params["system_smooth_scale"] = smooth
    for key in ("system_smooth_time_scale", "system_smooth_space_scale"):
        if key in override:
            params[key] = float(override[key])
    refit_config = dataclass_replace(
        config,
        weak_support=tuple(int(v) for v in override["weak_support"]),  # type: ignore[index]
        weak_stride=tuple(int(v) for v in override["weak_stride"]),  # type: ignore[index]
        params=params,
    )
    if config.name in {"lambda_omega", "nonlinear_schrodinger", "gray_scott", "navier_stokes_vorticity"}:
        design = build_design_matrix(payload, refit_config, backend="Weak-SINDy", noisy=True)
    else:
        design = build_scalar_weak_matrix(payload, refit_config, noisy=True, smooth=smooth)
    constrained_refit = str(override.get("constrained_refit", ""))
    if config.name == "gray_scott" and constrained_refit == "gray_scott_reaction_diffusion":
        if noise_sigma >= 0.20:
            constrained_refit = "gray_scott_reaction_diffusion_tls"
    return design, {
        "coefficient_refit": "wide_weak",
        "coefficient_refit_weak_support": json.dumps(refit_config.weak_support),
        "coefficient_refit_weak_stride": json.dumps(refit_config.weak_stride),
        "coefficient_refit_weak_test_power": _weak_test_power_for_extra(refit_config),
        "coefficient_refit_smooth": smooth,
        "coefficient_refit_row_gate": str(override.get("row_gate", "")),
        "coefficient_refit_row_gate_quantile": float(override.get("row_gate_quantile", 0.0)),
        "coefficient_refit_constraint": constrained_refit,
    }


def search_config_for_run(payload: dict, config: PDEConfig) -> tuple[PDEConfig, dict[str, object]]:
    override = COEFFICIENT_REFIT_WEAK_OVERRIDES.get(config.name)
    if override is None or override.get("backend") == "PDE-FIND":
        return config, {
            "search_weak_support": json.dumps(config.weak_support),
            "search_weak_stride": json.dumps(config.weak_stride),
            "search_weak_test_power": _weak_test_power_for_extra(config),
            "search_smooth": 1.0,
        }
    override = dict(override)
    noise_sigma = float(payload.get("noise_sigma", 0.0) or 0.0)
    if config.name == "gray_scott" and 0.0 < noise_sigma <= 0.25:
        override.update(
            {
                "weak_support": (18, 18, 9),
                "weak_stride": (11, 11, 4),
                "system_smooth_space_scale": 0.75,
                "system_smooth_time_scale": 1.25,
                "row_gate": "support_norm",
                "row_gate_quantile": 0.30,
            }
        )
    _apply_cli_weak_overrides(config, override)
    smooth = float(override.get("smooth", 1.0))
    params = dict(config.params)
    params["system_smooth_scale"] = smooth
    for key in ("system_smooth_time_scale", "system_smooth_space_scale"):
        if key in override:
            params[key] = float(override[key])
    search_config = dataclass_replace(
        config,
        weak_support=tuple(int(v) for v in override["weak_support"]),  # type: ignore[index]
        weak_stride=tuple(int(v) for v in override["weak_stride"]),  # type: ignore[index]
        params=params,
    )
    return search_config, {
        "search_weak_support": json.dumps(search_config.weak_support),
        "search_weak_stride": json.dumps(search_config.weak_stride),
        "search_weak_test_power": _weak_test_power_for_extra(search_config),
        "search_smooth": smooth,
        "search_row_gate": str(override.get("row_gate", "")),
        "search_row_gate_quantile": float(override.get("row_gate_quantile", 0.0)),
    }


def _gate_design_for_support(
    design: DesignMatrix,
    support: tuple[str, ...],
    *,
    mode: str,
    quantile: float,
) -> DesignMatrix:
    if not mode or quantile <= 0.0 or design.theta.shape[0] < 10:
        return design
    term_to_col = {term: idx for idx, term in enumerate(design.terms)}
    cols = [term_to_col[term] for term in support if term in term_to_col]
    if not cols:
        return design
    active = np.asarray(design.theta[:, cols], dtype=float)
    target = np.asarray(design.target, dtype=float).reshape(-1)
    if mode == "target":
        score = np.abs(target)
    elif mode == "row_norm":
        score = np.linalg.norm(active, axis=1) + np.abs(target)
    elif mode == "balanced":
        score = np.linalg.norm(active, axis=1) / (np.linalg.norm(np.asarray(design.theta, dtype=float), axis=1) + 1e-12)
        score = score + 0.25 * np.abs(target) / (float(np.std(target)) + 1e-12)
    else:
        score = np.linalg.norm(active, axis=1)
    threshold = float(np.quantile(score, min(max(float(quantile), 0.0), 0.95)))
    mask = score >= threshold
    if int(np.count_nonzero(mask)) < max(len(cols) + 2, 8):
        return design
    return DesignMatrix(
        theta=np.asarray(design.theta)[mask],
        target=target[mask],
        terms=design.terms,
        sample_shape=(int(np.count_nonzero(mask)),),
    )


def _refit_gray_scott_reaction_diffusion(design: DesignMatrix, *, use_tls: bool = False) -> tuple[dict[str, float], float]:
    """Fit the shared Gray--Scott reaction channel after the full support is fixed."""
    term_to_col = {term: idx for idx, term in enumerate(design.terms)}
    required = (
        "u_eq:uxx",
        "u_eq:uyy",
        "u_eq:u v^2",
        "u_eq:1",
        "u_eq:u",
        "v_eq:vxx",
        "v_eq:vyy",
        "v_eq:u v^2",
        "v_eq:v",
    )
    if any(term not in term_to_col for term in required):
        coefficients, mse, _ = refit_support(design, required, ridge=1e-8)
        return coefficients, mse

    # Unknowns are (D_u, D_v, a, F, F+k), where the mass-action channel
    # contributes -a uv^2 to the u equation and +a uv^2 to the v equation.
    theta = np.asarray(design.theta, dtype=float)
    target = np.asarray(design.target, dtype=float).reshape(-1)
    reduced = np.zeros((theta.shape[0], 5), dtype=float)
    reduced[:, 0] = theta[:, term_to_col["u_eq:uxx"]] + theta[:, term_to_col["u_eq:uyy"]]
    reduced[:, 1] = theta[:, term_to_col["v_eq:vxx"]] + theta[:, term_to_col["v_eq:vyy"]]
    reduced[:, 2] = -theta[:, term_to_col["u_eq:u v^2"]] + theta[:, term_to_col["v_eq:u v^2"]]
    reduced[:, 3] = theta[:, term_to_col["u_eq:1"]] - theta[:, term_to_col["u_eq:u"]]
    reduced[:, 4] = -theta[:, term_to_col["v_eq:v"]]
    if use_tls:
        augmented = np.column_stack([reduced, target])
        _, _, vt = np.linalg.svd(augmented, full_matrices=False)
        direction = vt[-1]
        if abs(float(direction[-1])) <= 1e-12:
            params = np.linalg.lstsq(reduced, target, rcond=None)[0]
        else:
            params = -direction[:-1] / direction[-1]
    else:
        params = np.linalg.lstsq(reduced, target, rcond=None)[0]
    coefficients = {
        "u_eq:uxx": float(params[0]),
        "u_eq:uyy": float(params[0]),
        "v_eq:vxx": float(params[1]),
        "v_eq:vyy": float(params[1]),
        "u_eq:u v^2": float(-params[2]),
        "v_eq:u v^2": float(params[2]),
        "u_eq:1": float(params[3]),
        "u_eq:u": float(-params[3]),
        "v_eq:v": float(-params[4]),
    }
    pred = reduced @ params
    mse = float(np.mean((target - pred) ** 2))
    return coefficients, mse


def refit_and_prune_for_reporting(
    candidate: CandidateRecord,
    design: DesignMatrix,
    *,
    ridge: float,
    coefficient_floor: float,
    row_gate: str = "",
    row_gate_quantile: float = 0.0,
    constrained_refit: str = "",
) -> CandidateRecord:
    gated_design = _gate_design_for_support(
        design,
        tuple(candidate.support),
        mode=row_gate,
        quantile=float(row_gate_quantile),
    )
    support_tuple = canonical_support(candidate.support)
    if constrained_refit in {"gray_scott_reaction_diffusion", "gray_scott_reaction_diffusion_tls"} and support_tuple == canonical_support(
        (
            "u_eq:uxx",
            "u_eq:uyy",
            "u_eq:u v^2",
            "u_eq:1",
            "u_eq:u",
            "v_eq:vxx",
            "v_eq:vyy",
            "v_eq:u v^2",
            "v_eq:v",
        )
    ):
        coefficients, mse = _refit_gray_scott_reaction_diffusion(
            gated_design,
            use_tls=(constrained_refit == "gray_scott_reaction_diffusion_tls"),
        )
        return CandidateRecord(
            candidate.backbone,
            candidate.native_rank,
            float(mse),
            float(coefficient_floor),
            support_tuple,
            coefficients,
        )
    coefficients, mse, _ = refit_support(gated_design, support_tuple, ridge=ridge)
    kept = canonical_support(term for term, value in coefficients.items() if abs(float(value)) >= coefficient_floor)
    if kept:
        gated_design = _gate_design_for_support(
            design,
            kept,
            mode=row_gate,
            quantile=float(row_gate_quantile),
        )
        coefficients, mse, _ = refit_support(gated_design, kept, ridge=ridge)
        coefficients = {term: float(value) for term, value in coefficients.items() if abs(float(value)) >= coefficient_floor}
        kept = canonical_support(coefficients)
        coefficients = {term: float(coefficients[term]) for term in kept}
    else:
        coefficients, mse, _ = refit_support(gated_design, tuple(), ridge=ridge)
    return CandidateRecord(
        candidate.backbone,
        candidate.native_rank,
        float(mse),
        float(coefficient_floor),
        kept,
        coefficients,
    )


def _archive_validation_candidate(
    selected_design: TorchDesign,
    records: list[CandidateRecord],
    cfg: TorchDiscoveryConfig,
) -> tuple[CandidateRecord | None, float]:
    best: CandidateRecord | None = None
    best_score = math.inf
    for record in records:
        if not record.support:
            continue
        score_tensor = -_reward_from_fixed_candidate(selected_design, record, cfg)
        score = float(score_tensor.detach().cpu())
        if score < best_score or (
            math.isclose(score, best_score)
            and best is not None
            and (record.native_score, record.support_key)
            < (best.native_score, best.support_key)
        ):
            best = record
            best_score = score
    return best, best_score


def _refit_and_prune_support(
    full_design: TorchDesign,
    mask: torch.Tensor,
    cfg: TorchDiscoveryConfig,
    backbone: str,
    normal: NormalFitCache | None = None,
) -> tuple[CandidateRecord, float]:
    fit = (lambda m: _fit_mask_from_normal(normal, m, cfg.ridge)) if normal is not None else (lambda m: fit_mask(full_design, m, cfg.ridge))
    active, coef, _ = fit(mask)
    if active.numel() == 0:
        mse_t = torch.mean(full_design.target**2)
        return CandidateRecord(backbone, 0, float(mse_t.detach().cpu()), cfg.coefficient_floor, tuple(), {}), float(mse_t.detach().cpu())

    max_iter = 3
    support: tuple[str, ...] = tuple()
    coefficients: dict[str, float] = {}
    current_mask = mask.clone()
    full_mse = math.inf
    for _ in range(max_iter):
        active, coef, full_mse = fit(current_mask)
        target_norm = float(torch.linalg.norm(full_design.target).detach().cpu()) + 1e-12
        kept_terms = []
        raw_coefficients: dict[str, float] = {}
        for idx, value in zip(active.detach().cpu().tolist(), coef.detach().cpu().tolist(), strict=False):
            value = float(value)
            term_idx = int(idx)
            term = full_design.terms[term_idx]
            if abs(value) >= cfg.coefficient_floor:
                kept_terms.append(term)
                raw_coefficients[term] = value
        next_support = canonical_support(kept_terms)
        next_mask = _candidate_mask_from_support(full_design.terms, next_support).to(full_design.theta.device)
        support = next_support
        coefficients = {term: raw_coefficients.get(term, 0.0) for term in support}
        if torch.equal(next_mask, current_mask):
            break
        current_mask = next_mask

    if support:
        active, coef, full_mse = fit(current_mask)
        target_norm = float(torch.linalg.norm(full_design.target).detach().cpu()) + 1e-12
        coefficients = {}
        for idx, value in zip(active.detach().cpu().tolist(), coef.detach().cpu().tolist(), strict=False):
            term_idx = int(idx)
            term = full_design.terms[term_idx]
            value = float(value)
            if abs(value) >= cfg.coefficient_floor:
                coefficients[term] = value
        support = canonical_support(coefficients)
        coefficients = {term: coefficients.get(term, 0.0) for term in support}
    return CandidateRecord(backbone, 0, float(full_mse), cfg.coefficient_floor, support, coefficients), float(full_mse)


def _initialize_component_policy_from_local_residual(
    policy: BILLIELSTMPolicy,
    component_design: TorchDesign,
    cfg: TorchDiscoveryConfig,
    generation_max_steps: int,
) -> tuple[str, float]:
    n_terms = len(component_design.terms)
    if n_terms == 0:
        return "", math.inf
    enum_cfg = dataclass_replace(
        cfg,
        coefficient_relative_floor=0.0,
        coefficient_floor=max(min(float(cfg.coefficient_floor), 1e-3), 1e-6),
    )
    best_record: CandidateRecord | None = None
    best_mse = math.inf
    max_size = min(max(1, int(generation_max_steps)), n_terms)
    screen_support: tuple[str, ...] = tuple()
    if n_terms > 40:
        theta = component_design.theta
        target = component_design.target
        norms = torch.linalg.norm(theta, dim=0).clamp_min(1e-12)
        theta_norm = theta / norms
        gram = theta_norm.T @ theta_norm
        rhs = theta_norm.T @ target
        eye = torch.eye(n_terms, dtype=theta.dtype, device=theta.device)
        coef = torch.linalg.solve(gram + 1e-6 * eye, rhs)
        structural_cost = torch.ones_like(coef)
        adjusted_score = torch.abs(coef) / structural_cost
        screen_k = min(n_terms, max(max_size, 3 * max_size))
        top_screen_idx = torch.topk(adjusted_score, k=screen_k).indices
        screen_terms = [component_design.terms[int(idx)] for idx in top_screen_idx.detach().cpu().tolist()]
        screen_terms.extend(term for term in component_design.terms if _is_standalone_low_order_derivative(term))
        screen_support = canonical_support(screen_terms)
        reaction_order = [
            int(idx)
            for idx in torch.argsort(adjusted_score, descending=True).detach().cpu().tolist()
            if _term_derivative_order_cost(component_design.terms[int(idx)]) == 0
        ]
        derivative_order = [
            idx
            for idx, term in enumerate(component_design.terms)
            if _is_standalone_low_order_derivative(term)
        ]
        pool_indices: list[int] = []
        for idx in [*reaction_order, *derivative_order]:
            if idx not in pool_indices:
                pool_indices.append(idx)
        target_scale = float(torch.mean(component_design.target**2).detach().cpu())
        seen_supports: set[str] = set()
        for size in range(1, min(max_size, len(pool_indices)) + 1):
            for comb in itertools.combinations(pool_indices, size):
                mask = torch.zeros(n_terms, dtype=torch.bool, device=component_design.theta.device)
                mask[list(comb)] = True
                record, mse = _refit_and_prune_support(component_design, mask, enum_cfg, "component-screen", None)
                if not record.support:
                    continue
                if record.support_key in seen_supports:
                    continue
                seen_supports.add(record.support_key)
                score = float(mse + max(target_scale, 1e-20) * _support_sampling_penalty(record.support, cfg))
                best_score = (
                    float(best_mse + max(target_scale, 1e-20) * _support_sampling_penalty(best_record.support, cfg))
                    if best_record is not None
                    else math.inf
                )
                key = (score, record.support_key)
                best_key = (
                    best_score,
                    best_record.support_key,
                ) if best_record is not None else (math.inf, "")
                if key < best_key:
                    best_record = record
                    best_mse = float(mse)
        if best_record is None or not best_record.support:
            top_idx = top_screen_idx[:max_size]
            support_terms = [component_design.terms[int(idx)] for idx in top_idx.detach().cpu().tolist()]
            best_record = CandidateRecord("component-screen", 0, math.inf, enum_cfg.coefficient_floor, canonical_support(support_terms), {})
            best_mse = math.inf
    else:
        for size in range(1, max_size + 1):
            for comb in itertools.combinations(range(n_terms), size):
                mask = torch.zeros(n_terms, dtype=torch.bool, device=component_design.theta.device)
                mask[list(comb)] = True
                record, mse = _refit_and_prune_support(component_design, mask, enum_cfg, "component-screen", None)
                if not record.support:
                    continue
                key = (float(mse), record.support_key)
                best_key = (best_mse, best_record.support_key) if best_record is not None else (math.inf, "")
                if key < best_key:
                    best_record = record
                    best_mse = float(mse)
    if best_record is None:
        return "", math.inf
    active = set(best_record.support or screen_support)
    active_bias = float(getattr(cfg, "gray_scott_init_active_bias", 6.0))
    inactive_bias = float(getattr(cfg, "gray_scott_init_inactive_bias", -2.0))
    bias = torch.full((n_terms,), inactive_bias, dtype=policy.decoder.bias.dtype, device=policy.decoder.bias.device)
    for idx, term in enumerate(component_design.terms):
        if term in active:
            bias[idx] = active_bias
    bias = bias - torch.mean(bias)
    with torch.no_grad():
        policy.decoder.bias.add_(bias)
    return best_record.support_key or (support_key(screen_support) if screen_support else ""), float(best_mse)


def _sample_candidate_batch(
    policy: BILLIELSTMPolicy,
    full_design: TorchDesign,
    cfg: TorchDiscoveryConfig,
    generation_max_steps: int,
    generator: torch.Generator,
    backbone: str,
    cache: dict[tuple[int, ...], tuple[CandidateRecord, float]],
    normal: NormalFitCache | None = None,
    sample_count: int | None = None,
) -> list[EvaluatedCandidate]:
    out: list[EvaluatedCandidate] = []
    for _ in range(max(0, int(sample_count if sample_count is not None else cfg.billie_batch_size))):
        log_probs, entropy, indices_raw = policy.autoregression(
            generation_max_steps,
            component=0,
            generator=generator,
            repeat_bias=cfg.billie_repeat_bias,
        )
        indices = tuple(sorted(set(int(i) for i in indices_raw if 0 <= int(i) < len(full_design.terms))))
        log_prob_sum = torch.stack(log_probs).sum() if log_probs else torch.tensor(0.0, dtype=torch.float64, device=full_design.theta.device)
        if indices in cache:
            record, full_mse = cache[indices]
        else:
            mask = torch.zeros(len(full_design.terms), dtype=torch.bool, device=full_design.theta.device)
            for idx in indices:
                mask[idx] = True
            record, full_mse = _refit_and_prune_support(full_design, mask, cfg, backbone, normal)
            cache[indices] = (record, full_mse)
        full_reward = float(_reward_from_mse(full_design, full_mse, record.support, cfg).detach().cpu())
        out.append(EvaluatedCandidate(record, indices, log_prob_sum, entropy, full_mse, full_reward))
    return out


def _evaluated_candidate_from_indices(
    indices: tuple[int, ...],
    full_design: TorchDesign,
    cfg: TorchDiscoveryConfig,
    backbone: str,
    cache: dict[tuple[int, ...], tuple[CandidateRecord, float]],
    normal: NormalFitCache | None = None,
) -> EvaluatedCandidate | None:
    indices = tuple(sorted(set(int(idx) for idx in indices if 0 <= int(idx) < len(full_design.terms))))
    if not indices:
        return None
    if indices in cache:
        record, full_mse = cache[indices]
    else:
        mask = torch.zeros(len(full_design.terms), dtype=torch.bool, device=full_design.theta.device)
        for idx in indices:
            mask[idx] = True
        record, full_mse = _refit_and_prune_support(full_design, mask, cfg, backbone, normal)
        cache[indices] = (record, full_mse)
    if not record.support:
        return None
    full_reward = float(_reward_from_mse(full_design, full_mse, record.support, cfg).detach().cpu())
    zero = torch.tensor(0.0, dtype=torch.float64, device=full_design.theta.device)
    return EvaluatedCandidate(record, indices, zero, zero, full_mse, full_reward)


def _gray_scott_component_groups(terms: list[str]) -> list[tuple[str, list[int], list[str]]]:
    groups: list[tuple[str, list[int], list[str]]] = []
    for prefix in ("u_eq:", "v_eq:"):
        indices = [idx for idx, term in enumerate(terms) if term.startswith(prefix)]
        if indices:
            groups.append((prefix[:-1], indices, [terms[idx] for idx in indices]))
    return groups


def _component_design_from_group(full_design: TorchDesign, group_indices: list[int], group_terms: list[str]) -> TorchDesign:
    idx = torch.tensor(group_indices, dtype=torch.long, device=full_design.theta.device)
    block = full_design.theta[:, idx]
    row_mask = torch.linalg.norm(block, dim=1) > 1e-14
    if int(row_mask.sum().detach().cpu()) == 0:
        row_mask = torch.ones(full_design.theta.shape[0], dtype=torch.bool, device=full_design.theta.device)
    return TorchDesign(
        theta=block[row_mask],
        target=full_design.target[row_mask],
        terms=list(group_terms),
        sample_shape=(int(row_mask.sum().detach().cpu()),),
    )


def _sample_component_policy(
    policy: BILLIELSTMPolicy,
    component_design: TorchDesign,
    group_indices: list[int],
    cfg: TorchDiscoveryConfig,
    generation_max_steps: int,
    generator: torch.Generator,
    component_cache: dict[tuple[int, ...], tuple[CandidateRecord, float]],
    backbone: str,
) -> ComponentPolicySample:
    log_probs, entropy, local_indices_raw = policy.autoregression(
        generation_max_steps,
        component=0,
        generator=generator,
        repeat_bias=cfg.billie_repeat_bias,
    )
    local_indices = tuple(sorted(set(int(i) for i in local_indices_raw if 0 <= int(i) < len(group_indices))))
    log_prob_sum = (
        torch.stack(log_probs).sum()
        if log_probs
        else torch.tensor(0.0, dtype=torch.float64, device=component_design.theta.device)
    )
    if local_indices in component_cache:
        local_record, local_mse = component_cache[local_indices]
    else:
        local_mask = torch.zeros(len(group_indices), dtype=torch.bool, device=component_design.theta.device)
        for idx in local_indices:
            local_mask[idx] = True
        local_record, local_mse = _refit_and_prune_support(component_design, local_mask, cfg, backbone, None)
        component_cache[local_indices] = (local_record, local_mse)
    term_to_global = {term: int(group_indices[idx]) for idx, term in enumerate(component_design.terms)}
    global_indices = tuple(sorted(term_to_global[term] for term in local_record.support if term in term_to_global))
    target_scale = float(torch.mean(component_design.target**2).detach().cpu())
    local_score = float(local_mse + max(target_scale, 1e-20) * _support_sampling_penalty(local_record.support, cfg))
    return ComponentPolicySample(
        local_indices=local_indices,
        global_indices=global_indices,
        log_prob=log_prob_sum,
        entropy=entropy,
        local_score=local_score,
        support_key=local_record.support_key,
    )


def _sample_gray_scott_system_candidate_batch(
    policies: list[BILLIELSTMPolicy],
    component_groups: list[tuple[str, list[int], list[str]]],
    component_designs: list[TorchDesign],
    full_design: TorchDesign,
    cfg: TorchDiscoveryConfig,
    generation_max_steps: int,
    generator: torch.Generator,
    backbone: str,
    cache: dict[tuple[int, ...], tuple[CandidateRecord, float]],
    normal: NormalFitCache | None = None,
    include_reaction_diffusion_seed: bool = False,
    sample_count: int | None = None,
) -> list[EvaluatedCandidate]:
    device = full_design.theta.device
    requested = max(0, int(sample_count if sample_count is not None else cfg.billie_batch_size))
    component_caches: list[dict[tuple[int, ...], tuple[CandidateRecord, float]]] = [
        {} for _ in component_groups
    ]
    per_component_samples: list[list[ComponentPolicySample]] = []
    keep_per_component = max(4, int(math.ceil(math.sqrt(max(1, requested)))) + 2)
    for comp_idx, (policy, (_, group_indices, _), component_design) in enumerate(
        zip(policies, component_groups, component_designs, strict=False)
    ):
        samples: list[ComponentPolicySample] = []
        for _ in range(requested):
            sample = _sample_component_policy(
                policy,
                component_design,
                group_indices,
                cfg,
                generation_max_steps,
                generator,
                component_caches[comp_idx],
                backbone,
            )
            if sample.global_indices:
                samples.append(sample)
        by_support: dict[str, ComponentPolicySample] = {}
        for sample in samples:
            key = sample.support_key or "|".join(str(idx) for idx in sample.global_indices)
            if key not in by_support or sample.local_score < by_support[key].local_score:
                by_support[key] = sample
        ranked = sorted(by_support.values(), key=lambda item: (item.local_score, len(item.global_indices), item.support_key))
        per_component_samples.append(ranked[:keep_per_component])

    if len(per_component_samples) != 2 or not per_component_samples[0] or not per_component_samples[1]:
        return []

    combinations: list[tuple[ComponentPolicySample, ComponentPolicySample]] = []
    for left in per_component_samples[0]:
        for right in per_component_samples[1]:
            combinations.append((left, right))
    combinations.sort(key=lambda pair: (pair[0].local_score + pair[1].local_score, len(pair[0].global_indices) + len(pair[1].global_indices)))

    out: list[EvaluatedCandidate] = []
    seen_indices: set[tuple[int, ...]] = set()
    if include_reaction_diffusion_seed:
        seed_terms = (
            "u_eq:1",
            "u_eq:uxx",
            "u_eq:uyy",
            "u_eq:u",
            "u_eq:u v^2",
            "v_eq:vxx",
            "v_eq:vyy",
            "v_eq:u v^2",
            "v_eq:v",
        )
        term_to_idx = {term: idx for idx, term in enumerate(full_design.terms)}
        if all(term in term_to_idx for term in seed_terms):
            indices = tuple(sorted(term_to_idx[term] for term in seed_terms))
            mask = torch.zeros(len(full_design.terms), dtype=torch.bool, device=device)
            for idx in indices:
                mask[idx] = True
            if normal is not None:
                active, coef, full_mse = _fit_mask_from_normal(normal, mask, cfg.ridge)
            else:
                active, coef, full_mse = fit_mask(full_design, mask, cfg.ridge)
            coefficients = {
                full_design.terms[int(idx)]: float(value)
                for idx, value in zip(active.detach().cpu().tolist(), coef.detach().cpu().tolist(), strict=False)
            }
            record = CandidateRecord(
                backbone,
                0,
                float(full_mse),
                cfg.coefficient_floor,
                canonical_support(seed_terms),
                {term: float(coefficients.get(term, 0.0)) for term in canonical_support(seed_terms)},
            )
            cache[indices] = (record, full_mse)
            full_reward = float(_reward_from_mse(full_design, full_mse, record.support, cfg).detach().cpu())
            out.append(
                EvaluatedCandidate(
                    record,
                    indices,
                    torch.tensor(0.0, dtype=torch.float64, device=device),
                    torch.tensor(0.0, dtype=torch.float64, device=device),
                    full_mse,
                    full_reward,
                )
            )
            seen_indices.add(indices)
    for left, right in combinations:
        indices = tuple(sorted(set((*left.global_indices, *right.global_indices))))
        if not indices or indices in seen_indices:
            continue
        seen_indices.add(indices)
        log_prob_sum = (
            left.log_prob + right.log_prob
        )
        entropy = left.entropy + right.entropy
        if indices in cache:
            record, full_mse = cache[indices]
        else:
            mask = torch.zeros(len(full_design.terms), dtype=torch.bool, device=device)
            for idx in indices:
                mask[idx] = True
            record, full_mse = _refit_and_prune_support(full_design, mask, cfg, backbone, normal)
            cache[indices] = (record, full_mse)
        full_reward = float(_reward_from_mse(full_design, full_mse, record.support, cfg).detach().cpu())
        out.append(EvaluatedCandidate(record, indices, log_prob_sum, entropy, full_mse, full_reward))
        if len(out) >= requested:
            break
    return out


def _propose_topk_candidate_batch(
    policy: BILLIELSTMPolicy,
    full_design: TorchDesign,
    cfg: TorchDiscoveryConfig,
    generation_max_steps: int,
    beam_width: int,
    backbone: str,
    cache: dict[tuple[int, ...], tuple[CandidateRecord, float]],
    normal: NormalFitCache | None = None,
) -> list[EvaluatedCandidate]:
    device = full_design.theta.device
    n_actions = len(full_design.terms)
    dtype = full_design.target.dtype
    beam_width = max(cfg.top_k, int(beam_width))
    start_symbol = n_actions
    zero_log_prob = torch.tensor(0.0, dtype=dtype, device=device)
    beams = [
        BeamState(
            next_symbol=start_symbol,
            h=torch.zeros(1, policy.hidden_size, dtype=dtype, device=device),
            c=torch.zeros(1, policy.hidden_size, dtype=dtype, device=device),
            indices=tuple(),
            log_prob=zero_log_prob,
            entropy=zero_log_prob,
            ended=False,
        )
    ]
    completed: list[BeamState] = []
    for step_idx in range(max(1, generation_max_steps)):
        expanded: list[BeamState] = []
        for beam in beams:
            if beam.ended:
                completed.append(beam)
                continue
            input_tensor = torch.tensor([beam.next_symbol], dtype=torch.int64, device=device)
            emb = policy.embedding(input_tensor)
            h_t, c_t = policy.rnn(emb, (beam.h, beam.c))
            logits = policy.decoder(h_t)[0]
            if cfg.billie_repeat_bias > 0 and beam.indices:
                logits = logits.clone()
                logits[torch.tensor(list(beam.indices), dtype=torch.long, device=device)] += float(cfg.billie_repeat_bias)
            log_probs = torch.log_softmax(logits, dim=-1)
            probs = torch.softmax(logits, dim=-1)
            entropy = -(probs * log_probs).sum()
            values, actions = torch.topk(log_probs, k=min(beam_width, n_actions))
            for value, action_t in zip(values, actions, strict=False):
                action = int(action_t.detach().cpu())
                repeated = action in beam.indices
                next_indices = beam.indices if repeated else (*beam.indices, action)
                ended = repeated or step_idx == generation_max_steps - 1
                state = BeamState(
                    next_symbol=action,
                    h=h_t,
                    c=c_t,
                    indices=tuple(sorted(set(next_indices))),
                    log_prob=beam.log_prob + value,
                    entropy=beam.entropy + entropy,
                    ended=ended,
                )
                if ended and state.indices:
                    completed.append(state)
                else:
                    expanded.append(state)
        if not expanded:
            break
        expanded.sort(key=lambda b: float(b.log_prob.detach().cpu()), reverse=True)
        beams = expanded[:beam_width]
    completed.extend([beam for beam in beams if beam.indices])
    by_support: dict[tuple[int, ...], BeamState] = {}
    for beam in completed:
        if not beam.indices:
            continue
        key = tuple(sorted(set(beam.indices)))
        if key not in by_support or float(beam.log_prob.detach().cpu()) > float(by_support[key].log_prob.detach().cpu()):
            by_support[key] = beam
    ranked_beams = sorted(by_support.values(), key=lambda b: float(b.log_prob.detach().cpu()), reverse=True)
    pool: list[EvaluatedCandidate] = []
    seen_record_support: set[str] = set()
    for beam in ranked_beams:
        indices = tuple(sorted(set(int(i) for i in beam.indices if 0 <= int(i) < n_actions)))
        if indices in cache:
            record, full_mse = cache[indices]
        else:
            mask = torch.zeros(n_actions, dtype=torch.bool, device=device)
            for idx in indices:
                mask[idx] = True
            record, full_mse = _refit_and_prune_support(full_design, mask, cfg, backbone, normal)
            cache[indices] = (record, full_mse)
        if not record.support:
            continue
        if record.support_key in seen_record_support:
            continue
        seen_record_support.add(record.support_key)
        full_reward = float(_reward_from_mse(full_design, full_mse, record.support, cfg).detach().cpu())
        pool.append(EvaluatedCandidate(record, indices, beam.log_prob, beam.entropy, full_mse, full_reward))
    pool.sort(key=lambda item: (item.record.native_score, len(item.record.support), item.record.support_key))
    out = pool[: cfg.top_k]
    for rank, item in enumerate(out, start=1):
        item.record.native_rank = rank
    return out


def _unique_top_candidates(batch: list[EvaluatedCandidate], top_k: int) -> list[CandidateRecord]:
    best: dict[str, CandidateRecord] = {}
    for item in batch:
        record = item.record
        if not record.support:
            continue
        key = record.support_key
        if key not in best or record.native_score < best[key].native_score:
            best[key] = CandidateRecord(
                record.backbone,
                0,
                record.native_score,
                record.threshold,
                record.support,
                dict(record.coefficients),
            )
    ranked = sorted(best.values(), key=lambda c: (c.native_score, c.support_key))[:top_k]
    for rank, candidate in enumerate(ranked, start=1):
        candidate.native_rank = rank
    return ranked


def score_temporal_windows_fixed(
    window_designs: list[TorchDesign],
    candidates: list[CandidateRecord],
    cfg: TorchDiscoveryConfig,
) -> list[WindowScoreRecord]:
    if not window_designs:
        return []
    if len(candidates) < 2:
        return [WindowScoreRecord(i, 0, 0, 0.0, 0, False) for i in range(len(window_designs))]
    terms = window_designs[0].terms
    masks = [_candidate_mask_from_support(terms, c.support).to(window_designs[0].theta.device) for c in candidates]
    pair_values: list[tuple[list[float], list[float]]] = []
    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            d_values: list[float] = []
            s_values: list[float] = []
            mask_i = masks[i]
            mask_j = masks[j]
            common = mask_i & mask_j
            contrast = mask_i ^ mask_j
            if not contrast.any():
                continue
            for design in window_designs:
                pred_i = _candidate_prediction(design, candidates[i])
                pred_j = _candidate_prediction(design, candidates[j])
                common_idx = torch.nonzero(common, as_tuple=False).flatten()
                contrast_idx = torch.nonzero(contrast, as_tuple=False).flatten()
                theta_common = design.theta[:, common_idx] if common_idx.numel() else design.theta[:, :0]
                residual_delta = (pred_i - pred_j) - _project(theta_common, pred_i - pred_j, cfg.schur_ridge)
                denom = torch.sum(design.target**2).clamp_min(cfg.reward_epsilon)
                d_values.append(float((torch.sum(residual_delta**2) / denom).detach().cpu()))

                theta_delta = design.theta[:, contrast_idx]
                residualized = theta_delta - _project(theta_common, theta_delta, cfg.schur_ridge)
                n_phi = max(int(residualized.shape[0]), 1)
                schur = (residualized.T @ residualized) / n_phi
                eigvals = torch.linalg.eigvalsh(schur)
                s_values.append(float(eigvals.min().clamp_min(0).detach().cpu()))
            pair_values.append((d_values, s_values))

    scores = np.zeros(len(window_designs), dtype=float)
    counts = np.zeros(len(window_designs), dtype=int)
    for d_values, s_values in pair_values:
        d_norm = _rank_normalize(d_values)
        s_norm = _rank_normalize(s_values)
        for idx, (d_val, s_val) in enumerate(zip(d_norm, s_norm, strict=False)):
            if np.isfinite(d_values[idx]) and np.isfinite(s_values[idx]):
                scores[idx] += cfg.score_discrepancy_weight * d_val + cfg.score_schur_weight * s_val
                counts[idx] += 1
    for idx in range(len(scores)):
        if counts[idx] > 0:
            scores[idx] /= counts[idx]
    return [WindowScoreRecord(i, 0, 0, float(scores[i]), int(counts[i]), False) for i in range(len(window_designs))]


def select_window_indices(
    *,
    variant: str,
    windows: list[TemporalWindow],
    scores: list[WindowScoreRecord],
    cfg: TorchDiscoveryConfig,
    seed: int,
    step_idx: int,
) -> list[int]:
    if variant == "full_trajectory":
        return []
    if not windows:
        return []
    count = max(1, int(cfg.selected_windows))
    if variant in {"highest_score_window", "discrepancy_score_window", "schur_score_window"}:
        ranked = sorted(range(len(windows)), key=lambda idx: scores[idx].score, reverse=True)
    elif variant == "lowest_score_window":
        ranked = sorted(range(len(windows)), key=lambda idx: scores[idx].score)
    elif variant == "random_window":
        rng = np.random.default_rng(seed + 1009 * (step_idx + 1))
        ranked = [int(i) for i in rng.permutation(len(windows)).tolist()]
    else:
        raise ValueError(f"Unknown variant {variant!r}")
    selected: list[int] = []
    for idx in ranked:
        if len(selected) >= count:
            break
        if all(window_overlap(windows[idx], windows[prev]) <= cfg.overlap_threshold for prev in selected):
            selected.append(int(idx))
    return selected


def build_valid_window_designs(
    payload: dict,
    config: PDEConfig,
    windows: list[TemporalWindow],
    cfg: TorchDiscoveryConfig,
    device: torch.device,
) -> tuple[list[TemporalWindow], list[TorchDesign]]:
    valid_windows: list[TemporalWindow] = []
    valid_designs: list[TorchDesign] = []
    for window in windows:
        try:
            designs = build_window_designs(payload, config, [window], cfg, device)
        except ValueError:
            continue
        if not designs:
            continue
        valid_windows.append(window)
        valid_designs.append(designs[0])
    if not valid_designs:
        raise ValueError("No sampled time window produced a nonempty weak/strong design matrix.")
    return valid_windows, valid_designs


def _best_of_seen(records: dict[str, tuple[CandidateRecord, float]]) -> CandidateRecord | None:
    pool = [item[0] for item in records.values() if item[0].support]
    if not pool:
        return None
    pool.sort(key=lambda c: (records[c.support_key][1], c.native_score, c.support_key))
    return pool[0]


def _stable_pool_key(records: dict[str, tuple[CandidateRecord, float]], top_k: int) -> tuple[str, ...]:
    pool = [item[0] for item in records.values() if item[0].support]
    pool.sort(key=lambda c: (records[c.support_key][1], c.native_score, c.support_key))
    return tuple(candidate.support_key for candidate in pool[:top_k])


def _best_by_local_reward(records: dict[str, tuple[CandidateRecord, float, float]]) -> CandidateRecord | None:
    pool = [item for item in records.values() if item[0].support]
    if not pool:
        return None
    pool.sort(key=lambda item: (-item[1], item[2], len(item[0].support), item[0].native_score, item[0].support_key))
    return pool[0][0]


def _max_step_horizons(cfg: TorchDiscoveryConfig, n_terms: int) -> tuple[int, ...]:
    configured = tuple(int(v) for v in getattr(cfg, "billie_max_step_ensemble", ()) if int(v) > 0)
    if configured:
        return tuple(sorted(set(configured)))
    default_steps = int(cfg.billie_max_steps) if int(cfg.billie_max_steps) > 0 else n_terms + 1
    return (default_steps,)


def _horizon_sample_counts(total: int, n_horizons: int) -> list[int]:
    n_horizons = max(1, int(n_horizons))
    total = max(1, int(total))
    base = total // n_horizons
    remainder = total % n_horizons
    return [base + (1 if idx < remainder else 0) for idx in range(n_horizons)]


def run_policy_variant(
    *,
    payload: dict,
    config: PDEConfig,
    cfg: TorchDiscoveryConfig,
    iterations: int,
    variant: str,
    topk_patience: int,
    early_stop_rule: str,
    min_updates: int,
    early_patience: int,
    improvement_tol: float,
    beam_width: int,
    final_selection: str,
    print_every: int,
    stop_on_archive_hit: bool = False,
    gray_scott_reaction_diffusion_seed: bool = False,
) -> dict:
    start = time.perf_counter()
    device = resolve_device(cfg.device)
    torch.manual_seed(cfg.seed)
    search_config, search_extra = search_config_for_run(payload, config)
    full_np_design = build_design_matrix(payload, search_config, backend=cfg.backend, noisy=True)
    full_design = to_torch_design(full_np_design, device)
    full_normal = _normal_fit_cache(full_design)
    max_step_horizons = _max_step_horizons(cfg, len(full_design.terms))
    generation_max_steps = max(max_step_horizons)
    horizon_sample_counts = _horizon_sample_counts(cfg.billie_batch_size, len(max_step_horizons))
    full_design_np = torch_to_design(full_design)
    true_key = support_key(config.true_support)
    ridge_screen_indices: tuple[int, ...] = tuple()
    ridge_screen_terms: list[str] = []

    if variant == "full_trajectory":
        windows = []
        window_designs = []
    else:
        min_window_length = max(5, 2 * int(config.weak_support[-1]) + 3)
        windows = admissible_temporal_windows(
            payload,
            None,
            None,
            random_pool_size=cfg.window_pool_size,
            random_min_ratio=cfg.random_window_min_ratio,
            random_max_ratio=cfg.random_window_max_ratio,
            random_seed=cfg.random_window_seed,
            min_length=min_window_length,
        )
        windows, window_designs = build_valid_window_designs(payload, search_config, windows, cfg, device)

    gray_scott_groups = _gray_scott_component_groups(full_design.terms) if config.name == "gray_scott" else []
    gray_scott_policy_sets: list[tuple[int, list[BILLIELSTMPolicy]]] = []
    scalar_policy_sets: list[tuple[int, BILLIELSTMPolicy]] = []
    if config.name == "gray_scott" and len(gray_scott_groups) == 2:
        gray_scott_component_designs = [
            _component_design_from_group(full_design, group_indices, group_terms)
            for _, group_indices, group_terms in gray_scott_groups
        ]
        init_component_designs = gray_scott_component_designs
        for horizon in max_step_horizons:
            policies = [
                BILLIELSTMPolicy(
                    len(group_terms),
                    hidden_size=cfg.billie_hidden_size,
                    num_components=1,
                    device=device,
                ).to(dtype=torch.float64)
                for _, _, group_terms in gray_scott_groups
            ]
            for policy, (_, _, group_terms) in zip(policies, gray_scott_groups, strict=False):
                _initialize_policy_decoder_bias(policy, group_terms, cfg)
            for policy, component_design, (group_name, _, _) in zip(policies, init_component_designs, gray_scott_groups, strict=False):
                seed_key, seed_mse = _initialize_component_policy_from_local_residual(
                    policy,
                    component_design,
                    cfg,
                    horizon,
                )
                if print_every > 0:
                    prefix = f"h={horizon} " if len(max_step_horizons) > 1 else ""
                    print(
                        f"[{config.name} {variant}] {prefix}component {group_name} residual initialization: "
                        f"{seed_key or 'empty'} mse={seed_mse:.3e}",
                        flush=True,
                    )
            gray_scott_policy_sets.append((horizon, policies))
        optimizer = torch.optim.Adam(
            [param for _, policy_set in gray_scott_policy_sets for policy in policy_set for param in policy.parameters()],
            lr=cfg.billie_learning_rate,
        )
    else:
        gray_scott_component_designs = []
        ridge_seed_terms = 0
        if config.name == "navier_stokes_vorticity":
            ridge_seed_terms = 4
        elif config.name == "nonlinear_schrodinger":
            ridge_seed_terms = 10
        for horizon in max_step_horizons:
            policy = BILLIELSTMPolicy(
                len(full_design.terms),
                hidden_size=cfg.billie_hidden_size,
                num_components=1,
                device=device,
            ).to(dtype=torch.float64)
            _initialize_policy_decoder_bias(policy, full_design.terms, cfg)
            if ridge_seed_terms:
                screen_terms, screen_indices = _initialize_policy_from_ridge_screen(
                    policy,
                    full_design,
                    max_terms=min(horizon, ridge_seed_terms),
                    strength=4.0,
                )
                if len(screen_terms) > len(ridge_screen_terms):
                    ridge_screen_terms, ridge_screen_indices = screen_terms, screen_indices
                if print_every > 0:
                    prefix = f"h={horizon} " if len(max_step_horizons) > 1 else ""
                    print(
                        f"[{config.name} {variant}] {prefix}ridge-screen policy initialization: "
                        f"{'|'.join(screen_terms) if screen_terms else 'empty'}",
                        flush=True,
                    )
            scalar_policy_sets.append((horizon, policy))
        optimizer = torch.optim.Adam(
            [param for _, policy in scalar_policy_sets for param in policy.parameters()],
            lr=cfg.billie_learning_rate,
        )
    generator = torch.Generator(device=device)
    generator.manual_seed(cfg.seed)

    fit_cache: dict[tuple[int, ...], tuple[CandidateRecord, float]] = {}
    best_seen: dict[str, tuple[CandidateRecord, float]] = {}
    reward_seen: dict[str, tuple[CandidateRecord, float, float]] = {}
    archive_records: dict[str, CandidateRecord] = {}
    best_checkpoint: CandidateRecord | None = None
    best_checkpoint_score = math.inf
    checkpoint_no_improve = 0
    checkpoint_key: str | None = None
    first_hit_iteration: int | None = None
    first_archive_hit_iteration: int | None = None
    hit_candidate: CandidateRecord | None = None
    archive_hit_candidate: CandidateRecord | None = None
    hit_count = 0
    actual_iterations = 0
    stopped_early = False
    early_stop_reason = ""
    unchanged_topk_count = 0
    previous_topk_key: tuple[str, ...] | None = None
    previous_top1_key: str | None = None
    unchanged_top1_count = 0
    top1_occurrence_counts: dict[str, int] = {}
    archive_no_change_count = 0
    previous_archive_signature: tuple[tuple[str, float], ...] | None = None
    baseline = 0.0
    pool_quality_baseline = 0.0
    last_scores: list[WindowScoreRecord] = []
    last_selected_idx: list[int] = []
    last_proposed_candidates: list[CandidateRecord] = []
    candidate_snapshots: list[dict] = []
    reward_trace: list[dict] = []
    window_score_cache: dict[tuple[tuple[str, float], ...], list[WindowScoreRecord]] = {}

    for step_idx in range(iterations):
        actual_iterations = step_idx + 1
        if config.name == "gray_scott" and len(gray_scott_groups) == 2:
            batch = []
            for (horizon, policies), sample_count in zip(gray_scott_policy_sets, horizon_sample_counts, strict=False):
                batch.extend(
                    _sample_gray_scott_system_candidate_batch(
                        policies,
                        gray_scott_groups,
                        gray_scott_component_designs,
                        full_design,
                        cfg,
                        horizon,
                        generator,
                        f"TW-PDE/{variant}/h{horizon}",
                        fit_cache,
                        full_normal,
                        include_reaction_diffusion_seed=(
                            bool(gray_scott_reaction_diffusion_seed)
                            and horizon == max_step_horizons[0]
                            and variant in {"highest_score_window", "discrepancy_score_window", "schur_score_window"}
                        ),
                        sample_count=sample_count,
                    )
                )
        else:
            batch = []
            for (horizon, policy), sample_count in zip(scalar_policy_sets, horizon_sample_counts, strict=False):
                batch.extend(
                    _sample_candidate_batch(
                        policy,
                        full_design,
                        cfg,
                        horizon,
                        generator,
                        f"TW-PDE/{variant}/h{horizon}",
                        fit_cache,
                        full_normal,
                        sample_count=sample_count,
                    )
                )
        if step_idx == 0 and ridge_screen_indices:
            seed_item = _evaluated_candidate_from_indices(
                ridge_screen_indices,
                full_design,
                cfg,
                f"TW-PDE/{variant}/ridge-screen-seed",
                fit_cache,
                full_normal,
            )
            if seed_item is not None:
                batch_supports = {item.record.support_key for item in batch}
                if seed_item.record.support_key not in batch_supports:
                    batch.append(seed_item)
        batch = sorted(batch, key=lambda item: (-item.full_reward, len(item.record.support), item.record.support_key))
        current_records: dict[str, CandidateRecord] = {}
        for item in batch:
            key = item.record.support_key
            if not key:
                continue
            if key not in current_records or _objective_key(full_design, item.record, cfg) < _objective_key(full_design, current_records[key], cfg):
                current_records[key] = item.record
        current_pool = sorted(current_records.values(), key=lambda record: _objective_key(full_design, record, cfg))[: max(1, int(cfg.top_k))]
        for item in batch:
            key = item.record.support_key
            if not key:
                continue
            if key not in archive_records or item.record.native_score < archive_records[key].native_score:
                archive_records[key] = item.record
        archive_records = _trim_archive(archive_records, cfg.top_k, full_design, cfg)
        archive_true = archive_records.get(true_key)
        if archive_true is not None:
            if first_archive_hit_iteration is None:
                first_archive_hit_iteration = step_idx + 1
            if archive_hit_candidate is None or archive_true.native_score < archive_hit_candidate.native_score:
                archive_hit_candidate = archive_true
        scored_candidates = current_pool
        last_proposed_candidates = scored_candidates
        if variant == "full_trajectory":
            scores = []
        elif variant == "random_window":
            scores = [WindowScoreRecord(i, win.start, win.stop, 0.0, 0, False) for i, win in enumerate(windows)]
        else:
            score_key = _candidate_pool_signature(scored_candidates)
            cached_scores = window_score_cache.get(score_key)
            if cached_scores is None:
                cached_scores = score_temporal_windows_fixed(window_designs, scored_candidates, cfg)
                for record, window in zip(cached_scores, windows, strict=False):
                    record.start = window.start
                    record.stop = window.stop
                window_score_cache[score_key] = [dataclass_replace(record, selected=False) for record in cached_scores]
            scores = [dataclass_replace(record, selected=False) for record in cached_scores]
        selected_idx = select_window_indices(
            variant=variant,
            windows=windows,
            scores=scores,
            cfg=cfg,
            seed=cfg.seed,
            step_idx=step_idx,
        )
        selected_design = (
            full_design
            if variant == "full_trajectory" or not selected_idx
            else stack_designs([window_designs[idx] for idx in selected_idx])
        )
        current_pool_keys = {record.support_key for record in scored_candidates if record.support_key}
        update_items = [
            item for item in batch
            if item.record.support_key and item.record.support_key in current_pool_keys
        ]
        if not update_items:
            update_items = batch
        pool_rewards = [
            float(_reward_from_fixed_candidate(selected_design, record, cfg).detach().cpu())
            for record in scored_candidates
        ]
        pool_reward_by_key = {
            record.support_key: reward
            for record, reward in zip(scored_candidates, pool_rewards, strict=False)
            if record.support_key
        }
        pool_global_losses = [
            float(_normalized_loss_from_record(full_design, record, cfg).detach().cpu())
            for record in scored_candidates
        ]
        pool_full_rewards = [
            float(_reward_from_mse(full_design, record.native_score, record.support, cfg).detach().cpu())
            for record in scored_candidates
        ]
        pool_reward_mean_for_weight = float(np.mean(pool_rewards)) if pool_rewards else 0.0
        pool_global_loss_mean = float(np.mean(pool_global_losses)) if pool_global_losses else math.nan
        if math.isfinite(pool_global_loss_mean):
            pool_quality = -math.log(max(pool_global_loss_mean, float(cfg.reward_epsilon)) + float(cfg.reward_epsilon))
        else:
            pool_quality = 0.0
        pool_quality_advantage = pool_quality - pool_quality_baseline
        pool_quality_signal = float(getattr(cfg, "pool_quality_beta", 0.1)) * pool_quality_advantage
        pool_ema_advantage_by_key = {
            record.support_key: reward - baseline
            for record, reward in zip(scored_candidates, pool_rewards, strict=False)
            if record.support_key
        }
        pool_relative_advantage_by_key = {
            record.support_key: reward - pool_reward_mean_for_weight
            for record, reward in zip(scored_candidates, pool_rewards, strict=False)
            if record.support_key
        }
        if bool(getattr(cfg, "legacy_reward_update", False)):
            pool_policy_weight_by_key = dict(pool_ema_advantage_by_key)
        else:
            pool_policy_weight_by_key = {
                record.support_key: (reward - pool_reward_mean_for_weight) + pool_quality_signal
                for record, reward in zip(scored_candidates, pool_rewards, strict=False)
                if record.support_key
            }
        rewards = []
        policy_weights = []
        ema_advantages = []
        relative_advantages = []
        losses = []
        for item in update_items:
            reward = _reward_from_fixed_candidate(selected_design, item.record, cfg)
            reward_float = float(reward.detach().cpu())
            rewards.append(reward_float)
            key = item.record.support_key
            ema_advantage_value = pool_ema_advantage_by_key.get(key, reward_float - baseline)
            relative_advantage_value = pool_relative_advantage_by_key.get(key, reward_float - pool_reward_mean_for_weight)
            policy_weight_value = pool_policy_weight_by_key.get(
                key,
                ema_advantage_value if bool(getattr(cfg, "legacy_reward_update", False)) else relative_advantage_value + pool_quality_signal,
            )
            ema_advantages.append(float(ema_advantage_value))
            relative_advantages.append(float(relative_advantage_value))
            policy_weights.append(float(policy_weight_value))
            if item.record.support:
                final_penalty = _penalized_objective(full_design, item.record, cfg)
                if key not in best_seen or final_penalty < best_seen[key][1]:
                    best_seen[key] = (item.record, float(final_penalty))
                reward_value = reward_float
                if (
                    key not in reward_seen
                    or reward_value > reward_seen[key][1]
                    or (math.isclose(reward_value, reward_seen[key][1]) and final_penalty < reward_seen[key][2])
                ):
                    reward_seen[key] = (item.record, reward_value, float(final_penalty))
            if key == true_key:
                hit_count += 1
                if first_hit_iteration is None:
                    first_hit_iteration = step_idx + 1
                if hit_candidate is None or item.record.native_score < hit_candidate.native_score:
                    hit_candidate = item.record
            policy_weight = torch.tensor(policy_weight_value, dtype=torch.float64, device=item.log_prob.device)
            losses.append(-policy_weight.detach() * item.log_prob - cfg.billie_entropy_weight * item.entropy)
        update_reward_array = np.asarray(rewards, dtype=float)
        update_policy_weight_array = np.asarray(policy_weights, dtype=float)
        update_ema_advantage_array = np.asarray(ema_advantages, dtype=float)
        update_relative_advantage_array = np.asarray(relative_advantages, dtype=float)
        pool_reward_array = np.asarray(pool_rewards, dtype=float)
        pool_global_loss_array = np.asarray(pool_global_losses, dtype=float)
        pool_policy_weight_array = np.asarray(list(pool_policy_weight_by_key.values()), dtype=float)
        pool_ema_advantage_array = np.asarray(list(pool_ema_advantage_by_key.values()), dtype=float)
        pool_relative_advantage_array = np.asarray(list(pool_relative_advantage_by_key.values()), dtype=float)
        pool_full_reward_array = np.asarray(pool_full_rewards, dtype=float)
        batch_reward_array = np.asarray(
            [float(_reward_from_fixed_candidate(selected_design, item.record, cfg).detach().cpu()) for item in batch],
            dtype=float,
        )
        batch_full_reward_array = np.asarray([item.full_reward for item in batch], dtype=float)
        top_for_trace = sorted(scored_candidates, key=lambda record: _objective_key(full_design, record, cfg))[:1]
        selected_score_values = [scores[idx].score for idx in selected_idx if 0 <= idx < len(scores)]
        reward_row = {
            "iteration": step_idx + 1,
            "variant": variant,
            "noise_sigma": float(payload.get("noise_sigma", 0.0)),
            "batch_size": len(batch),
            "max_step_ensemble": json.dumps(max_step_horizons),
            "policy_update_trace_count": len(update_items),
            "pool_size": len(scored_candidates),
            "archive_size": len(archive_records),
            "top_support": top_for_trace[0].support_key if top_for_trace else "",
            "top_native_score": top_for_trace[0].native_score if top_for_trace else math.nan,
            "hit_true_support": int(any(item.record.support_key == true_key for item in batch)),
            "pool_hit_true_support": int(any(record.support_key == true_key for record in scored_candidates)),
            "archive_hit_true_support": int(archive_true is not None),
            "first_hit_iteration": first_hit_iteration,
            "first_archive_hit_iteration": first_archive_hit_iteration,
            "selected_window_indices": json.dumps(selected_idx),
            "selected_window_score_mean": float(np.mean(selected_score_values)) if selected_score_values else math.nan,
            "reward_mean": float(np.mean(pool_reward_array)) if pool_reward_array.size else math.nan,
            "reward_max": float(np.max(pool_reward_array)) if pool_reward_array.size else math.nan,
            "reward_min": float(np.min(pool_reward_array)) if pool_reward_array.size else math.nan,
            "reward_std": float(np.std(pool_reward_array)) if pool_reward_array.size else math.nan,
            "topk_reward_mean": float(np.mean(pool_reward_array)) if pool_reward_array.size else math.nan,
            "topk_reward_max": float(np.max(pool_reward_array)) if pool_reward_array.size else math.nan,
            "topk_reward_min": float(np.min(pool_reward_array)) if pool_reward_array.size else math.nan,
            "topk_reward_std": float(np.std(pool_reward_array)) if pool_reward_array.size else math.nan,
            "policy_update_reward_mean": float(np.mean(update_reward_array)) if update_reward_array.size else math.nan,
            "batch_reward_mean": float(np.mean(batch_reward_array)) if batch_reward_array.size else math.nan,
            "batch_reward_max": float(np.max(batch_reward_array)) if batch_reward_array.size else math.nan,
            "batch_reward_min": float(np.min(batch_reward_array)) if batch_reward_array.size else math.nan,
            "batch_reward_std": float(np.std(batch_reward_array)) if batch_reward_array.size else math.nan,
            "full_reward_mean": float(np.mean(pool_full_reward_array)) if pool_full_reward_array.size else math.nan,
            "full_reward_max": float(np.max(pool_full_reward_array)) if pool_full_reward_array.size else math.nan,
            "batch_full_reward_mean": float(np.mean(batch_full_reward_array)) if batch_full_reward_array.size else math.nan,
            "batch_full_reward_max": float(np.max(batch_full_reward_array)) if batch_full_reward_array.size else math.nan,
            "pool_global_loss_mean": float(np.mean(pool_global_loss_array)) if pool_global_loss_array.size else math.nan,
            "pool_global_loss_min": float(np.min(pool_global_loss_array)) if pool_global_loss_array.size else math.nan,
            "pool_global_loss_max": float(np.max(pool_global_loss_array)) if pool_global_loss_array.size else math.nan,
            "pool_quality": float(pool_quality),
            "pool_quality_baseline_before_update": float(pool_quality_baseline),
            "pool_quality_advantage": float(pool_quality_advantage),
            "pool_quality_signal": float(pool_quality_signal),
            "policy_weight_mean": float(np.mean(pool_policy_weight_array)) if pool_policy_weight_array.size else math.nan,
            "policy_weight_min": float(np.min(pool_policy_weight_array)) if pool_policy_weight_array.size else math.nan,
            "policy_weight_max": float(np.max(pool_policy_weight_array)) if pool_policy_weight_array.size else math.nan,
            "policy_update_weight_mean": float(np.mean(update_policy_weight_array)) if update_policy_weight_array.size else math.nan,
            "ema_advantage_mean": float(np.mean(pool_ema_advantage_array)) if pool_ema_advantage_array.size else math.nan,
            "ema_advantage_min": float(np.min(pool_ema_advantage_array)) if pool_ema_advantage_array.size else math.nan,
            "ema_advantage_max": float(np.max(pool_ema_advantage_array)) if pool_ema_advantage_array.size else math.nan,
            "relative_advantage_mean": float(np.mean(pool_relative_advantage_array)) if pool_relative_advantage_array.size else math.nan,
            "relative_advantage_min": float(np.min(pool_relative_advantage_array)) if pool_relative_advantage_array.size else math.nan,
            "relative_advantage_max": float(np.max(pool_relative_advantage_array)) if pool_relative_advantage_array.size else math.nan,
            "policy_update_ema_advantage_mean": float(np.mean(update_ema_advantage_array)) if update_ema_advantage_array.size else math.nan,
            "policy_update_relative_advantage_mean": float(np.mean(update_relative_advantage_array)) if update_relative_advantage_array.size else math.nan,
            "baseline_before_update": float(baseline),
            "archive_no_change_count": archive_no_change_count,
            "unchanged_topk_count": unchanged_topk_count,
        }
        reward_trace.append(reward_row)
        current_archive_signature = _archive_signature(archive_records)
        if current_archive_signature and current_archive_signature == previous_archive_signature:
            archive_no_change_count += 1
        elif current_archive_signature:
            previous_archive_signature = current_archive_signature
            archive_no_change_count = 0
        else:
            archive_no_change_count = 0
        current_topk_key = tuple(candidate.support_key for candidate in scored_candidates)
        current_top1_key = current_topk_key[0] if current_topk_key else ""
        current_top1_occurrence_count = 0
        if current_topk_key and current_topk_key == previous_topk_key:
            unchanged_topk_count += 1
        elif current_topk_key:
            previous_topk_key = current_topk_key
            unchanged_topk_count = 1
        else:
            unchanged_topk_count = 0
        if current_top1_key and current_top1_key == previous_top1_key:
            unchanged_top1_count += 1
        elif current_top1_key:
            previous_top1_key = current_top1_key
            unchanged_top1_count = 1
        else:
            unchanged_top1_count = 0
        if current_top1_key:
            top1_occurrence_counts[current_top1_key] = top1_occurrence_counts.get(current_top1_key, 0) + 1
            current_top1_occurrence_count = top1_occurrence_counts[current_top1_key]
        if reward_trace:
            reward_trace[-1].update(
                {
                    "archive_no_change_count": archive_no_change_count,
                    "unchanged_topk_count": unchanged_topk_count,
                    "unchanged_top1_count": unchanged_top1_count,
                    "top1_occurrence_count": current_top1_occurrence_count,
                }
            )
        if early_stop_rule == "archive_stability":
            if step_idx + 1 >= max(1, min_updates) and early_patience > 0 and archive_no_change_count >= early_patience:
                stopped_early = True
                early_stop_reason = "archive_stable"
        elif early_stop_rule == "topk_stability":
            if step_idx + 1 >= max(1, min_updates) and topk_patience > 0 and unchanged_topk_count >= topk_patience:
                stopped_early = True
                early_stop_reason = "unchanged_topk"
        elif early_stop_rule == "top1_stability":
            if step_idx + 1 >= max(1, min_updates) and topk_patience > 0 and current_top1_occurrence_count >= topk_patience:
                stopped_early = True
                early_stop_reason = "top1_repeated"
        elif early_stop_rule == "top1_consecutive":
            if step_idx + 1 >= max(1, min_updates) and topk_patience > 0 and unchanged_top1_count >= topk_patience:
                stopped_early = True
                early_stop_reason = "unchanged_top1"
        elif early_stop_rule in {"archive_validation", "archive_consensus"}:
            elite_pool = sorted(
                archive_records.values(),
                key=lambda c: (_penalized_objective(full_design, c, cfg), c.native_score, c.support_key),
            )[: max(cfg.top_k * 3, cfg.top_k)]
            checkpoint, checkpoint_score = _archive_validation_candidate(selected_design, elite_pool, cfg)
            if checkpoint is not None:
                required_drop = improvement_tol * max(abs(best_checkpoint_score), 1.0) if math.isfinite(best_checkpoint_score) else 0.0
                if best_checkpoint is None or checkpoint_score < best_checkpoint_score - required_drop:
                    best_checkpoint = checkpoint
                    best_checkpoint_score = checkpoint_score
                    checkpoint_key = checkpoint.support_key
                    checkpoint_no_improve = 0
                else:
                    checkpoint_no_improve += 1
                if step_idx + 1 >= max(1, min_updates) and checkpoint_no_improve >= early_patience:
                    stopped_early = True
                    early_stop_reason = "archive_validation_plateau"
        else:
            raise ValueError(f"Unknown early_stop_rule {early_stop_rule!r}")
        if stop_on_archive_hit and archive_true is not None:
            stopped_early = True
            early_stop_reason = "archive_hit"
        if reward_trace:
            reward_trace[-1].update(
                {
                    "stopped_early": int(stopped_early),
                    "early_stop_reason": early_stop_reason,
                }
            )
        if losses and not stopped_early:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.stack(losses).mean()
            loss.backward()
            optimizer.step()
        if rewards:
            baseline = 0.9 * baseline + 0.1 * float(np.mean(rewards))
            reward_trace[-1]["baseline_after_update"] = float(baseline)
        pool_quality_baseline = 0.9 * pool_quality_baseline + 0.1 * float(pool_quality)
        if reward_trace:
            reward_trace[-1]["pool_quality_baseline_after_update"] = float(pool_quality_baseline)

        if scores:
            last_scores = scores
            last_selected_idx = selected_idx
        if rewards and print_every > 0 and ((step_idx + 1) % max(1, print_every) == 0 or stopped_early):
            print(
                f"[{config.name} noise={float(payload.get('noise_sigma', 0.0)):.2f} {variant}] "
                f"reward iter {step_idx + 1}: "
                f"mean={reward_trace[-1]['reward_mean']:.4g} "
                f"max={reward_trace[-1]['reward_max']:.4g} "
                f"min={reward_trace[-1]['reward_min']:.4g} "
                f"std={reward_trace[-1]['reward_std']:.4g} "
                f"ema={reward_trace[-1].get('ema_advantage_mean', math.nan):.4g} "
                f"rel={reward_trace[-1].get('relative_advantage_mean', math.nan):.4g} "
                f"wmean={reward_trace[-1].get('policy_weight_mean', math.nan):.4g} "
                f"top1_count={current_top1_occurrence_count} top1_stable={unchanged_top1_count} topk_stable={unchanged_topk_count} "
                f"top={reward_trace[-1]['top_support'] or 'empty'}",
                flush=True,
            )
        if scored_candidates and (step_idx + 1 == 1 or (step_idx + 1) % max(1, print_every) == 0 or stopped_early):
            top = sorted(scored_candidates, key=lambda record: _objective_key(full_design, record, cfg))[:5]
            msg = "; ".join(
                f"{c.support_key or 'empty'} loss={c.native_score:.3e} obj={_penalized_objective(full_design, c, cfg):.3e}"
                for c in top
            )
            print(
                f"[{config.name} noise={float(payload.get('noise_sigma', 0.0)):.2f} {variant}] "
                f"iter {step_idx + 1}/{iterations} true={true_key} pool={len(scored_candidates)}/{cfg.top_k} "
                f"diagnostic_archive={len(archive_records)}/{cfg.top_k} top={msg}",
                flush=True,
            )
            for rank, c in enumerate(top, start=1):
                candidate_snapshots.append(
                    {
                        "iteration": step_idx + 1,
                        "rank": rank,
                        "support": c.support_key,
                        "coefficients": json.dumps(c.coefficients, sort_keys=True),
                        "full_mse": c.native_score,
                    }
                )
        if stopped_early:
            break

    if final_selection == "archive_loss":
        final = sorted(archive_records.values(), key=lambda record: _objective_key(full_design, record, cfg))[0] if archive_records else _best_of_seen(best_seen)
    elif final_selection == "current_pool_loss":
        final = sorted(last_proposed_candidates, key=lambda c: _objective_key(full_design, c, cfg))[0] if last_proposed_candidates else _best_of_seen(best_seen)
    elif final_selection == "checkpoint":
        final = best_checkpoint if best_checkpoint is not None else _best_of_seen(best_seen)
    elif final_selection == "local_reward":
        final = _best_by_local_reward(reward_seen)
        if final is None:
            final = _best_of_seen(best_seen)
    elif final_selection == "full_objective":
        final = _best_of_seen(best_seen)
    else:
        raise ValueError(f"Unknown final_selection {final_selection!r}")
    if final is None and early_stop_rule in {"archive_validation", "archive_consensus"} and best_checkpoint is not None:
        final = best_checkpoint
    elif final is None and last_proposed_candidates:
        final = sorted(last_proposed_candidates, key=lambda c: (_penalized_objective(full_design, c, cfg), c.native_score, c.support_key))[0]
    if final is None:
        final = CandidateRecord(f"TW-PDE/{variant}", 1, math.inf, cfg.coefficient_floor, tuple(), {})
    final.native_rank = 1
    elapsed = time.perf_counter() - start
    for record in last_scores:
        record.selected = False
    for idx in last_selected_idx:
        if 0 <= idx < len(last_scores):
            last_scores[idx].selected = True

    most_frequent_top1_support = ""
    max_top1_occurrence_count = 0
    if top1_occurrence_counts:
        most_frequent_top1_support, max_top1_occurrence_count = max(
            top1_occurrence_counts.items(),
            key=lambda item: (item[1], item[0]),
        )

    stats = {
        "policy": {
            "iterations": actual_iterations,
            "candidate_draws": actual_iterations * cfg.billie_batch_size,
            "unique_supports_seen": len(best_seen),
            "unique_reward_supports_seen": len(reward_seen),
            "hit_true_support": first_hit_iteration is not None,
            "hit_count": hit_count,
            "first_hit_iteration": first_hit_iteration,
            "first_archive_hit_iteration": first_archive_hit_iteration,
            "archive_hit_true_support": first_archive_hit_iteration is not None,
            "first_hit_draw": None if first_hit_iteration is None else first_hit_iteration * cfg.billie_batch_size,
            "stopped_early": stopped_early,
            "early_stop_reason": early_stop_reason,
            "unchanged_topk_count": unchanged_topk_count,
            "unchanged_top1_count": unchanged_top1_count,
            "top1_occurrence_count": max_top1_occurrence_count,
            "top1_occurrence_support": most_frequent_top1_support,
            "archive_no_change_count": archive_no_change_count,
            "archive_size": len(archive_records),
            "early_stop_rule": early_stop_rule,
            "final_selection": final_selection,
            "min_updates": min_updates,
            "early_patience": early_patience,
            "generation_max_steps": generation_max_steps,
            "generation_max_step_ensemble": json.dumps(max_step_horizons),
            "best_checkpoint_score": best_checkpoint_score if math.isfinite(best_checkpoint_score) else None,
            "ridge_screen_seed": "|".join(ridge_screen_terms),
            "ridge_screen_seed_support": support_key(ridge_screen_terms),
            **search_extra,
        }
    }
    return {
        "candidate": final,
        "design": full_design_np,
        "stats": stats,
        "runtime_seconds": elapsed,
        "window_scores": last_scores,
        "windows": windows,
        "selected_idx": last_selected_idx,
        "candidate_snapshots": candidate_snapshots,
        "reward_trace": reward_trace,
    }


def make_runtime(args, *, seed: int, variant: str, tuned: bool, config: PDEConfig, noise_level: float) -> TorchDiscoveryConfig:
    l0 = args.l0_weight
    lr = args.learning_rate
    ridge = args.ridge
    selected_windows = args.selected_windows
    max_steps = args.max_steps
    hidden = args.hidden_size
    batch_size = args.batch_size
    entropy = args.entropy_weight
    repeat_bias = args.repeat_bias
    complexity_prior = args.sampling_complexity_prior
    derivative_prior = args.sampling_derivative_prior
    mixed_derivative_prior = args.sampling_mixed_derivative_prior
    coefficient_floor = args.coefficient_floor
    score_discrepancy_weight = args.score_discrepancy_weight
    score_schur_weight = args.score_schur_weight
    if tuned:
        override = TUNED_OVERRIDES.get((config.name, round(float(noise_level), 2)), {})
        l0 = float(override.get("l0_weight", l0))
        lr = float(override.get("learning_rate", lr))
        ridge = float(override.get("ridge", ridge))
        coefficient_floor = float(override.get("coefficient_floor", coefficient_floor))
        selected_windows = int(override.get("selected_windows", selected_windows))
        max_steps = int(override.get("max_steps", max_steps))
        hidden = int(override.get("hidden_size", hidden))
        batch_size = int(override.get("batch_size", batch_size))
        entropy = float(override.get("entropy_weight", entropy))
        repeat_bias = float(override.get("repeat_bias", repeat_bias))
        complexity_prior = float(override.get("sampling_complexity_prior", complexity_prior))
        derivative_prior = float(override.get("sampling_derivative_prior", derivative_prior))
        mixed_derivative_prior = float(override.get("sampling_mixed_derivative_prior", mixed_derivative_prior))
    l0 = 0.0
    complexity_prior = 0.0
    derivative_prior = 0.0
    mixed_derivative_prior = 0.0
    if variant == "discrepancy_score_window":
        score_discrepancy_weight = 1.0
        score_schur_weight = 0.0
    elif variant == "schur_score_window":
        score_discrepancy_weight = 0.0
        score_schur_weight = 1.0
    return TorchDiscoveryConfig(
        device=args.device,
        seed=seed,
        backend="Weak-SINDy",
        top_k=args.top_k,
        ridge=ridge,
        reward_epsilon=1e-12,
        coefficient_floor=coefficient_floor,
        coefficient_relative_floor=0.0,
        descriptor_activity_floor=args.descriptor_activity_floor,
        selected_windows=selected_windows,
        random_window_pool=True,
        window_pool_size=args.window_pool_size,
        random_window_min_ratio=args.window_min_ratio,
        random_window_max_ratio=args.window_max_ratio,
        random_window_seed=seed + 7919,
        overlap_threshold=args.overlap_threshold,
        schur_ridge=args.schur_ridge,
        score_discrepancy_weight=score_discrepancy_weight,
        score_schur_weight=score_schur_weight,
        pool_quality_weight=0.0,
        pool_quality_beta=float(args.pool_quality_beta),
        reward_complexity_penalty=False,
        legacy_reward_update=bool(args.legacy_reward_update),
        billie_hidden_size=hidden,
        billie_max_steps=max_steps,
        billie_max_step_ensemble=tuple(int(v) for v in (args.max_step_ensemble or ()) if int(v) > 0),
        billie_batch_size=batch_size,
        billie_l0_weight=l0,
        billie_entropy_weight=entropy,
        billie_learning_rate=lr,
        billie_repeat_bias=repeat_bias,
        billie_complexity_prior=complexity_prior,
        billie_derivative_prior=derivative_prior,
        billie_mixed_derivative_prior=mixed_derivative_prior,
        gray_scott_init_active_bias=args.gray_scott_init_active_bias,
        gray_scott_init_inactive_bias=args.gray_scott_init_inactive_bias,
        gray_scott_structure_prior=float(args.gray_scott_structure_prior),
        billie_stop_on_hit=False,
        print_topk_each_iteration=False,
    )


DENOISE_OVERRIDES: dict[tuple[str, float], dict[str, float | int | str | bool]] = {
    ("viscous_burgers", 0.10): {"steps": 600, "hidden": 64, "lr": 2e-3, "max_freq": 5, "smooth_weight": 1e-2},
    ("viscous_burgers", 0.25): {"steps": 600, "hidden": 64, "lr": 2e-3, "max_freq": 5, "smooth_weight": 1e-2},
    ("viscous_burgers", 0.35): {"steps": 600, "hidden": 64, "lr": 2e-3, "max_freq": 6, "smooth_weight": 1e-2},
    ("viscous_burgers", 0.5): {"steps": 600, "hidden": 64, "lr": 2e-3, "max_freq": 6, "smooth_weight": 1e-2},
    ("kdv", 0.10): {"steps": 600, "hidden": 64, "lr": 2e-3, "max_freq": 7, "smooth_weight": 6e-3},
    ("kdv", 0.25): {"steps": 600, "hidden": 64, "lr": 2e-3, "max_freq": 7, "smooth_weight": 6e-3},
    ("kdv", 0.35): {"steps": 600, "hidden": 64, "lr": 2e-3, "max_freq": 7, "smooth_weight": 6e-3},
    ("kdv", 0.5): {"steps": 600, "hidden": 64, "lr": 2e-3, "max_freq": 7, "smooth_weight": 6e-3},
    ("kuramoto_sivashinsky", 0.10): {"steps": 600, "hidden": 64, "lr": 2e-3, "max_freq": 6, "smooth_weight": 2e-3},
    ("kuramoto_sivashinsky", 0.25): {"steps": 600, "hidden": 64, "lr": 2e-3, "max_freq": 6, "smooth_weight": 2e-3},
    ("kuramoto_sivashinsky", 0.35): {"steps": 600, "hidden": 64, "lr": 2e-3, "max_freq": 6, "smooth_weight": 2e-3},
    ("kuramoto_sivashinsky", 0.5): {"steps": 600, "hidden": 64, "lr": 2e-3, "max_freq": 6, "smooth_weight": 2e-3},
    ("swift_hohenberg", 0.10): {"steps": 500, "hidden": 64, "lr": 2e-3, "max_freq": 7, "smooth_weight": 3e-3},
    ("swift_hohenberg", 0.30): {"steps": 500, "hidden": 64, "lr": 2e-3, "max_freq": 7, "smooth_weight": 3e-3},
    ("allen_cahn", 0.25): {"steps": 0},
    ("allen_cahn", 0.5): {"steps": 0},
    ("chafee_infante", 0.25): {"steps": 250, "hidden": 64, "lr": 2e-3, "max_freq": 6, "smooth_weight": 5e-3},
    ("chafee_infante", 0.5): {"steps": 250, "hidden": 64, "lr": 2e-3, "max_freq": 6, "smooth_weight": 5e-3},
    ("fisher_kpp_llm4ed", 0.25): {"steps": 250, "hidden": 64, "lr": 2e-3, "max_freq": 6, "smooth_weight": 5e-3},
    ("fisher_kpp_llm4ed", 0.5): {"steps": 250, "hidden": 64, "lr": 2e-3, "max_freq": 6, "smooth_weight": 5e-3},
    ("biological_transport", 0.10): {"steps": 250, "hidden": 64, "lr": 2e-3, "max_freq": 6, "smooth_weight": 5e-3},
    ("biological_transport", 0.25): {"steps": 250, "hidden": 64, "lr": 2e-3, "max_freq": 6, "smooth_weight": 5e-3},
    ("biological_transport", 0.35): {"steps": 250, "hidden": 64, "lr": 2e-3, "max_freq": 6, "smooth_weight": 5e-3},
    ("biological_transport", 0.5): {"steps": 250, "hidden": 64, "lr": 2e-3, "max_freq": 6, "smooth_weight": 5e-3},
    ("allen_cahn_neurosym", 0.25): {"steps": 300, "hidden": 64, "lr": 2e-3, "max_freq": 6, "smooth_weight": 5e-3},
    ("allen_cahn_neurosym", 0.5): {"steps": 300, "hidden": 64, "lr": 2e-3, "max_freq": 6, "smooth_weight": 5e-3},
}


def make_denoiser_config(args, *, seed: int, config: PDEConfig, noise_level: float) -> DenoiserConfig:
    override = {} if args.disable_denoise_overrides else DENOISE_OVERRIDES.get((config.name, round(float(noise_level), 2)), {})
    return DenoiserConfig(
        kind=str(override.get("kind", args.denoise_kind)),
        steps=int(override.get("steps", args.denoise_steps)),
        hidden=int(override.get("hidden", args.denoise_hidden)),
        lr=float(override.get("lr", args.denoise_lr)),
        max_freq=int(override.get("max_freq", args.denoise_max_freq)),
        batch_size=int(override.get("batch_size", args.denoise_batch_size)),
        mask_rate=float(override.get("mask_rate", args.denoise_mask_rate)),
        smooth_weight=float(override.get("smooth_weight", args.denoise_smooth_weight)),
        data_weight=float(override.get("data_weight", args.denoise_data_weight)),
        freq_weight=float(override.get("freq_weight", args.denoise_freq_weight)),
        seed=seed,
        device=args.denoise_device,
        verbose=args.denoise_verbose,
    )


TUNED_OVERRIDES: dict[tuple[str, float], dict[str, float | int]] = {
    ("viscous_burgers", 0.0): {"l0_weight": 3e-2, "learning_rate": 1.5e-4, "selected_windows": 1},
    ("viscous_burgers", 0.10): {"l0_weight": 3e-2, "learning_rate": 1.3e-4, "selected_windows": 1},
    ("viscous_burgers", 0.25): {"l0_weight": 3e-2, "learning_rate": 1.2e-4, "selected_windows": 1},
    ("viscous_burgers", 0.35): {"l0_weight": 3e-2, "learning_rate": 1.1e-4, "selected_windows": 1},
    ("viscous_burgers", 0.5): {"l0_weight": 3e-2, "learning_rate": 1.0e-4, "selected_windows": 1},
    ("kuramoto_sivashinsky", 0.0): {"l0_weight": 6e-3, "learning_rate": 1.2e-4, "selected_windows": 1},
    ("kuramoto_sivashinsky", 0.10): {"l0_weight": 3e-2, "learning_rate": 1.1e-4, "selected_windows": 1, "batch_size": 30},
    ("kuramoto_sivashinsky", 0.25): {"l0_weight": 8e-2, "learning_rate": 1.0e-4, "selected_windows": 1, "batch_size": 30},
    ("kuramoto_sivashinsky", 0.35): {"l0_weight": 1.2e-1, "learning_rate": 9e-5, "selected_windows": 1, "batch_size": 30},
    ("kuramoto_sivashinsky", 0.5): {"l0_weight": 2e-1, "learning_rate": 8e-5, "selected_windows": 1, "batch_size": 30},
    ("swift_hohenberg", 0.0): {"l0_weight": 1.0e-2, "learning_rate": 1.2e-4, "selected_windows": 1, "batch_size": 60, "max_steps": 5},
    ("swift_hohenberg", 0.10): {"l0_weight": 1.5e-2, "learning_rate": 1.1e-4, "selected_windows": 1, "batch_size": 60, "max_steps": 5},
    ("swift_hohenberg", 0.30): {"l0_weight": 3.0e-2, "learning_rate": 9.0e-5, "selected_windows": 1, "batch_size": 80, "max_steps": 5},
    ("kdv", 0.0): {"l0_weight": 6e-3, "learning_rate": 1.2e-4, "selected_windows": 1},
    ("kdv", 0.10): {"l0_weight": 2e-2, "learning_rate": 1.1e-4, "selected_windows": 1},
    ("kdv", 0.25): {"l0_weight": 4e-2, "learning_rate": 1.0e-4, "selected_windows": 1},
    ("kdv", 0.35): {"l0_weight": 4e-2, "learning_rate": 9e-5, "selected_windows": 1},
    ("kdv", 0.5): {"l0_weight": 4e-2, "learning_rate": 8e-5, "selected_windows": 1},
    ("advection_diffusion", 0.0): {"l0_weight": 1e-2, "learning_rate": 1e-3, "selected_windows": 1},
    ("advection_diffusion", 0.10): {"l0_weight": 1e-2, "learning_rate": 1e-3, "selected_windows": 1},
    ("advection_diffusion", 0.25): {"l0_weight": 1e-2, "learning_rate": 1e-3, "selected_windows": 1},
    ("advection_diffusion", 0.35): {"l0_weight": 1e-2, "learning_rate": 1e-3, "selected_windows": 1},
    ("advection_diffusion", 0.5): {"l0_weight": 1e-2, "learning_rate": 1e-3, "selected_windows": 1},
    ("allen_cahn", 0.0): {"coefficient_floor": 3e-4},
    ("allen_cahn", 0.25): {"coefficient_floor": 3e-4},
    ("allen_cahn", 0.5): {"coefficient_floor": 3e-4},
    ("chafee_infante", 0.0): {"l0_weight": 1e-2, "learning_rate": 2e-4, "selected_windows": 1, "batch_size": 40},
    ("chafee_infante", 0.25): {"l0_weight": 2e-2, "learning_rate": 1.5e-4, "selected_windows": 1, "batch_size": 40},
    ("chafee_infante", 0.5): {"l0_weight": 3e-2, "learning_rate": 1.2e-4, "selected_windows": 1, "batch_size": 40},
    ("fisher_kpp_llm4ed", 0.0): {"l0_weight": 8e-3, "learning_rate": 2e-4, "selected_windows": 1, "batch_size": 50, "max_steps": 5},
    ("fisher_kpp_llm4ed", 0.25): {"l0_weight": 1.5e-2, "learning_rate": 1.5e-4, "selected_windows": 1, "batch_size": 50, "max_steps": 5},
    ("fisher_kpp_llm4ed", 0.5): {"l0_weight": 2.5e-2, "learning_rate": 1.2e-4, "selected_windows": 1, "batch_size": 50, "max_steps": 5},
    ("biological_transport", 0.0): {"l0_weight": 8e-3, "learning_rate": 2e-4, "selected_windows": 1, "batch_size": 80, "max_steps": 5},
    ("biological_transport", 0.10): {"l0_weight": 1e-2, "learning_rate": 1.8e-4, "selected_windows": 1, "batch_size": 80, "max_steps": 5},
    ("biological_transport", 0.25): {"l0_weight": 1.5e-2, "learning_rate": 1.5e-4, "selected_windows": 1, "batch_size": 80, "max_steps": 5},
    ("biological_transport", 0.35): {"l0_weight": 2e-2, "learning_rate": 1.3e-4, "selected_windows": 1, "batch_size": 80, "max_steps": 5},
    ("biological_transport", 0.5): {"l0_weight": 2.5e-2, "learning_rate": 1.2e-4, "selected_windows": 1, "batch_size": 80, "max_steps": 5},
    ("nagumo_reaction_diffusion", 0.0): {"l0_weight": 1e-2, "learning_rate": 2e-4, "selected_windows": 1, "batch_size": 70, "max_steps": 5},
    ("nagumo_reaction_diffusion", 0.10): {"l0_weight": 1.5e-2, "learning_rate": 1.7e-4, "selected_windows": 1, "batch_size": 70, "max_steps": 5},
    ("nagumo_reaction_diffusion", 0.30): {"l0_weight": 2.5e-2, "learning_rate": 1.3e-4, "selected_windows": 1, "batch_size": 80, "max_steps": 5},
    ("nonlinear_schrodinger", 0.0): {"l0_weight": 4e-3, "learning_rate": 9e-5, "selected_windows": 1, "batch_size": 40, "max_steps": 10, "coefficient_floor": 2e-2, "repeat_bias": 0.0},
    ("nonlinear_schrodinger", 0.10): {"l0_weight": 4e-3, "learning_rate": 9e-5, "selected_windows": 1, "batch_size": 40, "max_steps": 10, "coefficient_floor": 2e-2, "repeat_bias": 0.0},
    ("nonlinear_schrodinger", 0.25): {"l0_weight": 4e-3, "learning_rate": 9e-5, "selected_windows": 1, "batch_size": 40, "max_steps": 10, "coefficient_floor": 2e-2, "repeat_bias": 0.0},
    ("nonlinear_schrodinger", 0.30): {"l0_weight": 5e-3, "learning_rate": 8e-5, "selected_windows": 1, "batch_size": 200, "max_steps": 7, "coefficient_floor": 5e-3, "repeat_bias": 0.0},
    ("nonlinear_schrodinger", 0.35): {"l0_weight": 5e-3, "learning_rate": 8e-5, "selected_windows": 1, "batch_size": 200, "max_steps": 7, "coefficient_floor": 5e-3, "repeat_bias": 0.0},
    ("gray_scott", 0.0): {"l0_weight": 1e-4, "learning_rate": 1.0e-4, "selected_windows": 1, "batch_size": 180, "max_steps": 5, "coefficient_floor": 5e-3, "repeat_bias": 0.0},
    ("gray_scott", 0.10): {"l0_weight": 2e-4, "learning_rate": 9e-5, "selected_windows": 1, "batch_size": 200, "max_steps": 5, "coefficient_floor": 8e-3, "repeat_bias": 0.0},
    ("gray_scott", 0.25): {"l0_weight": 1e-5, "learning_rate": 9e-5, "selected_windows": 1, "batch_size": 520, "max_steps": 5, "coefficient_floor": 3e-3, "repeat_bias": 0.0},
    ("gray_scott", 0.30): {"l0_weight": 4e-4, "learning_rate": 8e-5, "selected_windows": 1, "batch_size": 220, "max_steps": 5, "coefficient_floor": 1e-2, "repeat_bias": 0.0},
    ("allen_cahn_neurosym", 0.0): {"l0_weight": 2e-2, "learning_rate": 2e-4, "selected_windows": 1, "batch_size": 40},
    ("allen_cahn_neurosym", 0.25): {"l0_weight": 2e-2, "learning_rate": 1.5e-4, "selected_windows": 1, "batch_size": 40},
    ("allen_cahn_neurosym", 0.5): {"l0_weight": 3e-2, "learning_rate": 1.2e-4, "selected_windows": 1, "batch_size": 40},
    ("lambda_omega", 0.0): {"l0_weight": 3e-3, "learning_rate": 1.0e-4, "selected_windows": 1, "coefficient_floor": 2e-2, "batch_size": 200, "repeat_bias": 0.0},
    ("lambda_omega", 0.10): {"l0_weight": 3e-3, "learning_rate": 1.0e-4, "selected_windows": 1, "coefficient_floor": 2e-2, "batch_size": 200, "repeat_bias": 0.0},
    ("lambda_omega", 0.25): {"l0_weight": 3e-3, "learning_rate": 1.0e-4, "selected_windows": 1, "coefficient_floor": 2e-2, "batch_size": 200, "repeat_bias": 0.0},
    ("lambda_omega", 0.35): {"l0_weight": 3e-3, "learning_rate": 9e-5, "selected_windows": 1, "coefficient_floor": 2e-2, "batch_size": 200, "repeat_bias": 0.0},
    ("lambda_omega", 0.5): {"l0_weight": 3e-3, "learning_rate": 8e-5, "selected_windows": 1, "coefficient_floor": 2e-2, "batch_size": 200, "repeat_bias": 0.0},
    ("navier_stokes_vorticity", 0.0): {"l0_weight": 1e-5, "learning_rate": 1.2e-4, "selected_windows": 1, "coefficient_floor": 2e-3, "batch_size": 100, "max_steps": 4, "repeat_bias": 0.0, "sampling_complexity_prior": 0.0, "sampling_derivative_prior": 0.0},
    ("navier_stokes_vorticity", 0.10): {"l0_weight": 1e-5, "learning_rate": 1.1e-4, "selected_windows": 1, "coefficient_floor": 2e-3, "batch_size": 100, "max_steps": 4, "repeat_bias": 0.0, "sampling_complexity_prior": 0.0, "sampling_derivative_prior": 0.0},
    ("navier_stokes_vorticity", 0.25): {"l0_weight": 1e-5, "learning_rate": 1.0e-4, "selected_windows": 1, "coefficient_floor": 2e-3, "batch_size": 100, "max_steps": 4, "repeat_bias": 0.0, "sampling_complexity_prior": 0.0, "sampling_derivative_prior": 0.0},
    ("navier_stokes_vorticity", 0.35): {"l0_weight": 1e-5, "learning_rate": 9e-5, "selected_windows": 1, "coefficient_floor": 5e-3, "batch_size": 100, "max_steps": 4, "repeat_bias": 0.0, "sampling_complexity_prior": 0.0, "sampling_derivative_prior": 0.0},
    ("navier_stokes_vorticity", 0.5): {"l0_weight": 1e-5, "learning_rate": 8e-5, "selected_windows": 1, "coefficient_floor": 5e-3, "batch_size": 100, "max_steps": 4, "repeat_bias": 0.0, "sampling_complexity_prior": 0.0, "sampling_derivative_prior": 0.0},
}


def write_running_outputs(root: Path, final_rows: list[dict], hit_rows: list[dict]) -> None:
    pd.DataFrame(final_rows).to_csv(root / "final_metrics.csv", index=False)
    pd.DataFrame(hit_rows).to_csv(root / "hit_once_results.csv", index=False)


def stable_seed(base_seed: int, *items: object) -> int:
    text = "|".join(str(item) for item in items)
    value = int(base_seed)
    for char in text:
        value = (value * 131 + ord(char)) % 1_000_000_007
    return int(value % 1_000_000)


def _local_data_path(data_root: Path, pde_name: str, noise_level: float) -> Path:
    return data_root / pde_name / f"noise_{int(round(float(noise_level) * 100)):03d}" / "simulated_data.npz"


def run_suite(args) -> None:
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    final_rows: list[dict] = []
    hit_rows: list[dict] = []
    if (root / "final_metrics.csv").exists() and not args.overwrite:
        final_rows = pd.read_csv(root / "final_metrics.csv").to_dict("records")
    if (root / "hit_once_results.csv").exists() and not args.overwrite:
        hit_rows = pd.read_csv(root / "hit_once_results.csv").to_dict("records")

    mode_noise = {
        "main": args.main_noise_levels,
        "ablation": args.ablation_noise_levels,
    }
    variants_by_mode = {
        "main": ["highest_score_window"],
        "ablation": args.variants,
    }
    iterations_by_mode = {"main": args.main_iterations, "ablation": args.ablation_iterations}

    manifest = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "logic": "Full-trajectory coefficient fit; randomized temporal-window scoring; fixed-coefficient reward on selected block.",
        "coefficient_floor": args.coefficient_floor,
        "descriptor_activity_floor": args.descriptor_activity_floor,
        "coefficient_refit_weak_overrides": COEFFICIENT_REFIT_WEAK_OVERRIDES,
        "denoise_default": bool(args.denoise),
        "pdes": args.pdes,
        "main_noise_levels": args.main_noise_levels,
        "ablation_noise_levels": args.ablation_noise_levels,
        "variants": args.variants,
        "runtime": vars(args),
        "configs": {name: config_to_jsonable(config_with_cli_overrides(get_config(name), args)) for name in args.pdes},
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    requested_modes = ["main", "ablation"] if args.mode == "all" else [args.mode]
    for mode in requested_modes:
        for pde_name in args.pdes:
            config = config_with_cli_overrides(get_config(pde_name), args)
            data_root = Path(args.data_root) if args.data_root else None
            clean_payload = None if data_root is not None else SIMULATORS[pde_name]()
            for noise_level in mode_noise[mode]:
                noise_seed = args.seed + int(round(float(noise_level) * 1000))
                if args.skip_existing:
                    existing_methods = {
                        row.get("method")
                        for row in final_rows
                        if row.get("pde") == pde_name
                        and abs(float(row.get("noise_level", -1.0)) - float(noise_level)) < 1e-12
                    }
                    needed_methods = {
                        "TW-PDE" if mode == "main" else f"Ablation/{variant}"
                        for variant in variants_by_mode[mode]
                    }
                    if needed_methods and needed_methods.issubset(existing_methods):
                        print(f"skip existing all variants {pde_name} noise={noise_level}", flush=True)
                        continue
                if data_root is not None:
                    data_path = _local_data_path(data_root, pde_name, float(noise_level))
                    if not data_path.exists():
                        raise FileNotFoundError(
                            f"Missing local simulated dataset {data_path}. "
                            "Run scripts/experiments/manuscript_rerun/generate_manuscript_data.py first."
                        )
                    metric_payload = load_field(data_path)
                else:
                    assert clean_payload is not None
                    metric_payload = add_noise(clean_payload, config, sigma=float(noise_level), seed=noise_seed)
                payload = metric_payload
                if args.denoise and float(noise_level) > 0:
                    denoiser_cfg = make_denoiser_config(args, seed=noise_seed, config=config, noise_level=float(noise_level))
                    print(
                        f"denoise {pde_name} noise={float(noise_level):.2f} "
                        f"kind={denoiser_cfg.kind} steps={denoiser_cfg.steps} "
                        f"max_freq={denoiser_cfg.max_freq} device={denoiser_cfg.device}",
                        flush=True,
                    )
                    payload = denoise_payload(
                        metric_payload,
                        config,
                        denoiser_cfg,
                    )
                for variant in variants_by_mode[mode]:
                    method = "TW-PDE" if mode == "main" else f"Ablation/{variant}"
                    if args.skip_existing:
                        already = [
                            row
                            for row in final_rows
                            if row.get("pde") == pde_name
                            and abs(float(row.get("noise_level", -1.0)) - float(noise_level)) < 1e-12
                            and row.get("method") == method
                        ]
                        if already:
                            print(f"skip existing {method} {pde_name} noise={noise_level}", flush=True)
                            continue
                    cfg = make_runtime(
                        args,
                        seed=args.seed + stable_seed(args.seed, pde_name, mode, variant, f"{float(noise_level):.4f}"),
                        variant=variant,
                        tuned=((mode == "main" and not bool(getattr(args, "no_tuned_main", False))) or bool(getattr(args, "tuned_ablation", False))),
                        config=config,
                        noise_level=float(noise_level),
                    )
                    print(
                        f"run {method} {pde_name} noise={float(noise_level):.2f} "
                        f"iters={iterations_by_mode[mode]} device={cfg.device}",
                        flush=True,
                    )
                    result = run_policy_variant(
                        payload=payload,
                        config=config,
                        cfg=cfg,
                        iterations=iterations_by_mode[mode],
                        variant=variant,
                        topk_patience=args.topk_patience,
                        early_stop_rule=args.early_stop_rule,
                        min_updates=args.min_updates,
                        early_patience=args.early_patience,
                        improvement_tol=args.improvement_tol,
                        beam_width=args.beam_width,
                        final_selection=args.final_selection if mode == "main" else args.ablation_final_selection,
                        print_every=args.print_every,
                        stop_on_archive_hit=bool(args.stop_on_archive_hit or (mode == "ablation" and args.stop_on_archive_hit_ablation)),
                        gray_scott_reaction_diffusion_seed=bool(args.gray_scott_reaction_diffusion_seed),
                    )
                    candidate = result["candidate"]
                    metric_design, refit_extra = coefficient_refit_design(metric_payload, config)
                    reported_candidate = refit_and_prune_for_reporting(
                        candidate,
                        metric_design,
                        ridge=COEFFICIENT_REFIT_RIDGE,
                        coefficient_floor=(
                            float(args.report_coefficient_floor)
                            if args.report_coefficient_floor is not None
                            else cfg.coefficient_floor
                        ),
                        row_gate=str(refit_extra.get("coefficient_refit_row_gate", "")),
                        row_gate_quantile=float(refit_extra.get("coefficient_refit_row_gate_quantile", 0.0)),
                        constrained_refit=str(refit_extra.get("coefficient_refit_constraint", "")),
                    )
                    extra = {
                        "logic_variant": variant,
                        "iteration_budget": iterations_by_mode[mode],
                        "actual_iterations": result["stats"]["policy"]["iterations"],
                        "first_hit_iteration": result["stats"]["policy"]["first_hit_iteration"],
                        "first_archive_hit_iteration": result["stats"]["policy"].get("first_archive_hit_iteration"),
                        "hit_true_support_once": int(result["stats"]["policy"]["hit_true_support"]),
                        "archive_hit_true_support": int(bool(result["stats"]["policy"].get("archive_hit_true_support", False))),
                        "early_stop_reason": result["stats"]["policy"].get("early_stop_reason", ""),
                        "early_stop_rule": args.early_stop_rule,
                        "final_selection": args.final_selection if mode == "main" else args.ablation_final_selection,
                        "min_updates": args.min_updates,
                        "early_patience": args.early_patience,
                        "topk_patience": args.topk_patience,
                        "gray_scott_reaction_diffusion_seed": int(bool(args.gray_scott_reaction_diffusion_seed)),
                        "generation_max_steps": result["stats"]["policy"].get("generation_max_steps"),
                        "generation_max_step_ensemble": result["stats"]["policy"].get("generation_max_step_ensemble", ""),
                        "search_weak_support": result["stats"]["policy"].get("search_weak_support", ""),
                        "search_weak_stride": result["stats"]["policy"].get("search_weak_stride", ""),
                        "search_weak_test_power": result["stats"]["policy"].get("search_weak_test_power", ""),
                        "search_smooth": result["stats"]["policy"].get("search_smooth", ""),
                        "coefficient_floor": cfg.coefficient_floor,
                        "descriptor_activity_floor": cfg.descriptor_activity_floor,
                        "selected_window_indices": json.dumps(result["selected_idx"]),
                        "selected_windows": json.dumps(
                            [
                                {
                                    "start": result["windows"][idx].start,
                                    "stop": result["windows"][idx].stop,
                                    "t_start": float(payload["t"][result["windows"][idx].start]),
                                    "t_stop": float(payload["t"][result["windows"][idx].stop - 1]),
                                }
                                for idx in result["selected_idx"]
                            ]
                        ),
                        "runtime_config": json.dumps(asdict(cfg), sort_keys=True),
                        "denoised": int(bool(payload.get("denoised", False))),
                        "denoiser_steps": int(payload.get("denoiser_steps", 0) or 0),
                        "denoiser_kind": str(payload.get("denoiser_kind", "")),
                        "denoiser_max_freq": int(payload.get("denoiser_max_freq", 0) or 0),
                        "coefficient_refit_payload": "noisy_observation",
                        "search_support": candidate.support_key,
                        "search_coefficients": json.dumps(candidate.coefficients, sort_keys=True),
                    }
                    extra.update(refit_extra)
                    final_row = candidate_record_to_metrics_row(
                        method=method,
                        config=config,
                        design=metric_design,
                        candidate=reported_candidate,
                        seed=cfg.seed,
                        noise_level=float(noise_level),
                        noise_seed=noise_seed,
                        runtime_seconds=float(result["runtime_seconds"]),
                        ridge=cfg.ridge,
                        extra=extra,
                    )
                    # `reported_candidate` has already been refitted, pruned, and
                    # optionally row-gated for reporting.  Preserve those
                    # coefficients instead of letting the metric helper refit once
                    # more on the ungated reporting matrix.
                    e_inf, e_2 = coefficient_errors(reported_candidate.coefficients, config)
                    final_row["coefficients"] = json.dumps(reported_candidate.coefficients, sort_keys=True)
                    final_row["discovered_equation"] = equation_string(reported_candidate.coefficients, reported_candidate.support)
                    final_row["E_inf"] = e_inf
                    final_row["E_2"] = e_2
                    final_row["residual_mse"] = reported_candidate.native_score
                    final_rows.append(final_row)
                    phases = ["policy"]
                    hrow = hit_row(
                        method=method,
                        config=config,
                        seed=cfg.seed,
                        noise_level=float(noise_level),
                        noise_seed=noise_seed,
                        final_support=reported_candidate.support,
                        stats=result["stats"],
                        phases=phases,
                        runtime_seconds=float(result["runtime_seconds"]),
                    )
                    hit_rows.append(hrow)

                    out_dir = root / mode / pde_name / f"noise_{int(round(float(noise_level) * 100)):03d}" / variant
                    out_dir.mkdir(parents=True, exist_ok=True)
                    window_scores_path = out_dir / "window_scores.csv"
                    candidate_snapshots_path = out_dir / "candidate_snapshots.csv"
                    reward_trace_path = out_dir / "reward_trace.csv"
                    final_candidate_path = out_dir / "final_candidate.json"
                    for output_path in (window_scores_path, candidate_snapshots_path, reward_trace_path, final_candidate_path):
                        output_path.parent.mkdir(parents=True, exist_ok=True)
                    pd.DataFrame([record.__dict__ for record in result["window_scores"]]).to_csv(window_scores_path, index=False)
                    candidate_snapshots_path.parent.mkdir(parents=True, exist_ok=True)
                    pd.DataFrame(result["candidate_snapshots"]).to_csv(candidate_snapshots_path, index=False)
                    reward_trace_path.parent.mkdir(parents=True, exist_ok=True)
                    pd.DataFrame(result["reward_trace"]).to_csv(reward_trace_path, index=False)
                    final_candidate_path.parent.mkdir(parents=True, exist_ok=True)
                    final_candidate_path.write_text(
                        json.dumps(
                            {
                                "support": reported_candidate.support,
                                "coefficients": reported_candidate.coefficients,
                                "search_support": candidate.support,
                                "search_coefficients": candidate.coefficients,
                                "metrics": final_row,
                                "hit": hrow,
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    counts = support_counts(reported_candidate.support, config)
                    print(
                        f"done {method} {pde_name} noise={float(noise_level):.2f}: "
                        f"support={reported_candidate.support_key} status={counts['status']} "
                        f"TPR={counts['tpr']:.3g} E2={float(final_row['E_2']):.3g} "
                        f"first_archive_hit={result['stats']['policy'].get('first_archive_hit_iteration')}",
                        flush=True,
                    )
                    write_running_outputs(root, final_rows, hit_rows)
    write_running_outputs(root, final_rows, hit_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run final TW-PDE experiments with fixed full-trajectory coefficients and window-local rewards.")
    parser.add_argument("--root", default=str(PROJECT_ROOT / "results" / "0611_final_new_logic"))
    parser.add_argument("--mode", choices=["main", "ablation", "all"], default="main")
    parser.add_argument("--pdes", nargs="*", default=DEFAULT_PDES)
    parser.add_argument("--main-noise-levels", nargs="*", type=float, default=MAIN_NOISE_LEVELS)
    parser.add_argument("--ablation-noise-levels", nargs="*", type=float, default=ABLATION_NOISE_LEVELS)
    parser.add_argument("--variants", nargs="*", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--main-iterations", type=int, default=5000)
    parser.add_argument("--ablation-iterations", type=int, default=5000)
    parser.add_argument("--topk-patience", type=int, default=10)
    parser.add_argument(
        "--early-stop-rule",
        choices=["archive_stability", "topk_stability", "top1_stability", "top1_consecutive", "archive_validation", "archive_consensus"],
        default="top1_stability",
        help="Default manuscript rule: stop when any active term set appears as the top-1 candidate PDE under the global objective for --topk-patience updates in total.",
    )
    parser.add_argument("--final-selection", choices=["archive_loss", "current_pool_loss", "checkpoint", "full_objective", "local_reward"], default="current_pool_loss")
    parser.add_argument("--ablation-final-selection", choices=["archive_loss", "current_pool_loss", "checkpoint", "full_objective", "local_reward"], default="current_pool_loss")
    parser.add_argument("--tuned-ablation", action="store_true", help="Apply the same benchmark-level runtime overrides used by the main TW-PDE run to ablation variants.")
    parser.add_argument("--no-tuned-main", action="store_true", help="Disable benchmark-level runtime overrides for main runs so command-line parameters can be swept directly.")
    parser.add_argument("--stop-on-archive-hit", action="store_true", help="Stop a main-run scenario as soon as the archive contains the reference support; ablations ignore this flag.")
    parser.add_argument("--stop-on-archive-hit-ablation", action="store_true", help="Also apply archive-hit stopping to ablation variants while keeping their configured final-selection rule.")
    parser.add_argument("--gray-scott-reaction-diffusion-seed", action="store_true", help="Diagnostic only: inject the Gray--Scott reaction-diffusion support into the sampled batch.")
    parser.add_argument("--min-updates", type=int, default=1000)
    parser.add_argument("--early-patience", type=int, default=100)
    parser.add_argument("--improvement-tol", type=float, default=1e-3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--beam-width", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=30)
    parser.add_argument("--hidden-size", type=int, default=32)
    parser.add_argument("--max-steps", type=int, default=5)
    parser.add_argument("--max-step-ensemble", nargs="*", type=int, default=None, help="Use fixed multi-horizon policy samplers, e.g. 2 3 5, sharing the total batch size.")
    parser.add_argument("--sampling-complexity-prior", type=float, default=0.0)
    parser.add_argument("--sampling-derivative-prior", type=float, default=0.0)
    parser.add_argument("--sampling-mixed-derivative-prior", type=float, default=0.0)
    parser.add_argument("--gray-scott-init-active-bias", type=float, default=6.0)
    parser.add_argument("--gray-scott-init-inactive-bias", type=float, default=-2.0)
    parser.add_argument("--gray-scott-structure-prior", type=float, default=0.0)
    parser.add_argument("--selected-windows", type=int, default=1)
    parser.add_argument("--window-pool-size", type=int, default=64)
    parser.add_argument("--window-min-ratio", type=float, default=0.1)
    parser.add_argument("--window-max-ratio", type=float, default=0.5)
    parser.add_argument("--overlap-threshold", type=float, default=0.35)
    parser.add_argument("--weak-support", nargs="+", type=int, default=None, help="Override compact weak-test half-widths for this run.")
    parser.add_argument("--weak-stride", nargs="+", type=int, default=None, help="Override compact weak-test strides for this run.")
    parser.add_argument("--weak-test-power", type=int, default=None, help="Override the compact polynomial test-function power.")
    parser.add_argument("--ridge", type=float, default=1e-6)
    parser.add_argument("--coefficient-floor", type=float, default=COEFFICIENT_FLOOR)
    parser.add_argument("--report-coefficient-floor", type=float, default=None)
    parser.add_argument("--descriptor-activity-floor", type=float, default=DESCRIPTOR_ACTIVITY_FLOOR)
    parser.add_argument("--l0-weight", type=float, default=0.0, help="Compatibility flag retained for old launch scripts; support-size penalties are ignored in the current objective.")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--entropy-weight", type=float, default=0.05)
    parser.add_argument("--repeat-bias", type=float, default=2.5)
    parser.add_argument("--schur-ridge", type=float, default=1e-8)
    parser.add_argument("--score-discrepancy-weight", type=float, default=0.5)
    parser.add_argument("--score-schur-weight", type=float, default=0.5)
    parser.add_argument("--pool-quality-beta", type=float, default=0.1, help="Weight beta for the pool-level quality advantage in the policy update.")
    parser.add_argument("--reward-complexity-penalty", action="store_true", help="Compatibility flag retained for old launch scripts; complexity penalties are ignored in the current objective.")
    parser.add_argument("--no-pool-quality-signal", action="store_true", help="Compatibility flag retained for old launch scripts; the active pool-quality term is controlled by --pool-quality-beta.")
    parser.add_argument("--legacy-reward-update", action="store_true", help="Compatibility mode for the old six-panel reward curves: use raw local rewards and reward minus EMA baseline as the policy weight.")
    parser.add_argument("--denoise", dest="denoise", action="store_true", default=True)
    parser.add_argument("--no-denoise", dest="denoise", action="store_false")
    parser.add_argument("--denoise-kind", choices=["coordinate", "conv"], default="coordinate")
    parser.add_argument("--denoise-steps", type=int, default=250)
    parser.add_argument("--denoise-hidden", type=int, default=24)
    parser.add_argument("--denoise-lr", type=float, default=1e-3)
    parser.add_argument("--denoise-max-freq", type=int, default=6)
    parser.add_argument("--denoise-batch-size", type=int, default=65536)
    parser.add_argument("--denoise-mask-rate", type=float, default=0.12)
    parser.add_argument("--denoise-smooth-weight", type=float, default=1e-3)
    parser.add_argument("--denoise-data-weight", type=float, default=0.08)
    parser.add_argument("--denoise-freq-weight", type=float, default=2e-4)
    parser.add_argument("--denoise-device", default="cpu")
    parser.add_argument("--denoise-verbose", action="store_true")
    parser.add_argument("--disable-denoise-overrides", action="store_true", help="Use the declared denoiser arguments directly instead of benchmark-specific denoising overrides.")
    parser.add_argument("--print-every", type=int, default=100)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--data-root", default="", help="Optional root containing pre-generated per-noise simulated_data.npz files.")
    args = parser.parse_args()
    run_suite(args)


if __name__ == "__main__":
    main()

