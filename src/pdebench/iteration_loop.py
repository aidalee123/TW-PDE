from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .backbones import CandidateRecord, run_all_backbones
from .certification import CertificationResult, certify, output_eligible
from .config import PDEConfig, get_config
from .library import get_observed_array, load_field, scalar_feature_arrays, support_key
from .simulators import append_trajectory_payload, generate_acquisition_payload, generate_default, trajectory_count


@dataclass
class RoundSummary:
    pde: str
    policy: str
    seed: int
    round: int
    n_trajectories: int
    n_candidates: int
    n_merged: int
    n_res: int
    n_out: int
    r_col: int
    true_retained_after_collinearity: int
    certified_singleton: int
    representative_support: str
    representative_residual: float
    next_acquisition_region: str
    next_acquisition_seed: int


def ensure_default_data(root: Path, pde: str, sigma: float = 0.30, seed: int = 2026) -> Path:
    path = root / "data" / pde / f"{pde}_default.npz"
    if not path.exists():
        generate_default(pde, root, sigma=sigma, seed=seed)
    return path


def run_round(payload: dict, config: PDEConfig, pde: str, policy: str, seed: int, round_index: int, top_k: int = 20) -> tuple[RoundSummary, list[CandidateRecord], list[CertificationResult], dict]:
    candidates = run_all_backbones(payload, config, top_k=top_k)
    certs, merged = certify(payload, config, candidates)
    n_res = sum(c.residual_pass for c in certs)
    n_out = sum(output_eligible(c) for c in certs)
    r_col = sum(c.residual_pass and len(c.support) >= 2 and not c.local_cert for c in certs)
    true_key = support_key(config.true_support)
    true_keep = int(any(c.support_key == true_key and output_eligible(c) for c in certs))
    eligible = [c for c in certs if output_eligible(c)]
    representative = min(eligible, key=lambda c: c.residual) if eligible else (min(certs, key=lambda c: c.residual) if certs else None)
    summary = RoundSummary(
        pde=pde,
        policy=policy,
        seed=seed,
        round=round_index,
        n_trajectories=trajectory_count(payload, config),
        n_candidates=len(candidates),
        n_merged=len(merged),
        n_res=n_res,
        n_out=n_out,
        r_col=r_col,
        true_retained_after_collinearity=true_keep,
        certified_singleton=int(n_out == 1),
        representative_support=representative.support_key if representative else "",
        representative_residual=float(representative.residual) if representative else np.nan,
        next_acquisition_region="",
        next_acquisition_seed=-1,
    )
    return summary, candidates, certs, merged


def _format_region(region: tuple[float, ...] | None) -> str:
    if region is None:
        return ""
    return ",".join(f"{value:.8g}" for value in region)


def _bounded_interval(center: float, width: float, a: float, b: float) -> tuple[float, float]:
    width = min(width, b - a)
    left = min(max(center - 0.5 * width, a), b - width)
    return (float(left), float(left + width))


def _bounded_rectangle(center_x: float, center_y: float, width_x: float, width_y: float, ax: float, bx: float, ay: float, by: float) -> tuple[float, float, float, float]:
    x0, x1 = _bounded_interval(center_x, width_x, ax, bx)
    y0, y1 = _bounded_interval(center_y, width_y, ay, by)
    return (x0, x1, y0, y1)


def _random_region(config: PDEConfig, rng: np.random.Generator) -> tuple[float, ...]:
    if config.name == "lambda_omega":
        ax, bx, ay, by = config.domain  # type: ignore[misc]
        wx = 0.16 * (bx - ax)
        wy = 0.16 * (by - ay)
        cx = rng.uniform(ax, bx)
        cy = rng.uniform(ay, by)
        return _bounded_rectangle(cx, cy, wx, wy, ax, bx, ay, by)
    a, b = config.domain  # type: ignore[misc]
    width = 0.16 * (b - a)
    center = rng.uniform(a, b)
    return _bounded_interval(center, width, a, b)


def _last_observed(payload: dict, config: PDEConfig) -> np.ndarray:
    arr = get_observed_array(payload, config, noisy=True)
    if config.name == "lambda_omega" and arr.ndim == 5:
        return arr[-1]
    if config.name != "lambda_omega" and arr.ndim == 3:
        return arr[-1]
    return arr


def _proposed_region(payload: dict, config: PDEConfig, certs: list[CertificationResult], rng: np.random.Generator) -> tuple[float, ...]:
    if config.name == "lambda_omega":
        uv = _last_observed(payload, config)
        x = np.asarray(payload["x"], dtype=float)
        y = np.asarray(payload["y"], dtype=float)
        u = uv[:, 0] if uv.ndim == 5 else uv[:, 0]  # kept explicit for array-shape readability
        v = uv[:, 1] if uv.ndim == 5 else uv[:, 1]
        score = np.mean(u**2 + v**2, axis=0)
        xi, yi = np.unravel_index(int(np.argmax(score)), score.shape)
        ax, bx, ay, by = config.domain  # type: ignore[misc]
        wx = 0.16 * (bx - ax)
        wy = 0.16 * (by - ay)
        cx = float(x[xi])
        cy = float(y[yi])
        return _bounded_rectangle(cx, cy, wx, wy, ax, bx, ay, by)

    u = _last_observed(payload, config)
    x = np.asarray(payload["x"], dtype=float)
    t = np.asarray(payload["t"], dtype=float)
    feats, ut = scalar_feature_arrays(u, x, t, config, smooth=0.8)
    eligible = [cert for cert in certs if output_eligible(cert)]
    predictions = []
    for cert in eligible[:20]:
        pred = np.zeros_like(ut)
        used = False
        for term, value in cert.coefficients.items():
            if term in feats:
                pred += value * feats[term]
                used = True
        if used:
            predictions.append(pred)
    if len(predictions) >= 2:
        score = np.var(np.stack(predictions, axis=0), axis=0).mean(axis=0)
    else:
        score = np.mean(np.abs(ut), axis=0)
    if config.boundary != "periodic" and score.size > 4:
        score[:2] = -np.inf
        score[-2:] = -np.inf
    if not np.all(np.isfinite(score)):
        return _random_region(config, rng)
    center = float(x[int(np.argmax(score))])
    a, b = config.domain  # type: ignore[misc]
    width = 0.16 * (b - a)
    return _bounded_interval(center, width, a, b)


def select_acquisition_region(
    payload: dict,
    config: PDEConfig,
    certs: list[CertificationResult],
    policy: str,
    seed: int,
    round_index: int,
) -> tuple[float, ...]:
    rng = np.random.default_rng(seed + 3571 * (round_index + 1) + (811 if policy == "random" else 0))
    if policy == "random":
        return _random_region(config, rng)
    return _proposed_region(payload, config, certs, rng)


def run_policy(
    root: Path,
    pde: str,
    policy: str = "proposed",
    seed: int = 2026,
    n_max: int = 8,
    base_sigma: float = 0.30,
    top_k: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    config = get_config(pde)
    default_path = ensure_default_data(root, pde, sigma=base_sigma, seed=seed)
    cumulative_payload = load_field(default_path)
    summaries: list[RoundSummary] = []
    final_candidates: list[dict] = []
    final_certs: list[dict] = []
    for n in range(n_max + 1):
        summary, candidates, certs, merged = run_round(cumulative_payload, config, pde, policy, seed, n, top_k=top_k)
        summaries.append(summary)
        if n == 0 and policy == "proposed":
            final_candidates = _candidate_rows(candidates, certs, merged, config, initial_only=True)
        if n == n_max:
            final_certs = _cert_rows(candidates, certs, merged, config, final_round=n)
        if n < n_max:
            region = select_acquisition_region(cumulative_payload, config, certs, policy, seed, n)
            acquisition_seed = seed + 1009 * (n + 1) + (53 if policy == "random" else 0)
            summaries[-1].next_acquisition_region = _format_region(region)
            summaries[-1].next_acquisition_seed = int(acquisition_seed)
            new_payload = generate_acquisition_payload(pde, seed=acquisition_seed, region=region, sigma=base_sigma)
            cumulative_payload = append_trajectory_payload(cumulative_payload, new_payload, config)
    return pd.DataFrame([asdict(s) for s in summaries]), pd.DataFrame(final_candidates), pd.DataFrame(final_certs)


def _candidate_rows(candidates, certs, merged, config: PDEConfig, initial_only: bool) -> list[dict]:
    cert_by_key = {c.support_key: c for c in certs}
    true_key = support_key(config.true_support)
    rows = []
    for cand in candidates:
        cert = cert_by_key.get(cand.support_key)
        rows.append(
            {
                "backbone": cand.backbone,
                "native_rank": cand.native_rank,
                "native_score": cand.native_score,
                "threshold": cand.threshold,
                "canonical_active_support": cand.support_key,
                "merged_support_id": cand.support_key,
                "residual_value": cert.residual if cert else np.nan,
                "epsilon": cert.epsilon if cert else np.nan,
                "residual_pass": bool(cert.residual_pass) if cert else False,
                "local_identifiability_index": cert.identifiability_index if cert else np.nan,
                "local_certification_flag": bool(cert.local_cert) if cert else False,
                "true_support_flag": cand.support_key == true_key,
                "final_round_status": "initial_native_top_path" if initial_only else "",
            }
        )
    return rows


def _cert_rows(candidates, certs, merged, config: PDEConfig, final_round: int) -> list[dict]:
    native_by_key = {}
    for cand in candidates:
        native_by_key.setdefault(cand.support_key, []).append(cand)
    rows = []
    for cert in certs:
        natives = native_by_key.get(cert.support_key, [])
        if natives:
            labels = ";".join(f"{n.backbone}#{n.native_rank}" for n in natives)
            score = min(n.native_score for n in natives)
        else:
            labels = ""
            score = np.nan
        rows.append(
            {
                "native_sources": labels,
                "native_score_min": score,
                "canonical_active_support": cert.support_key,
                "merged_support_id": cert.support_key,
                "residual_value": cert.residual,
                "epsilon": cert.epsilon,
                "residual_pass": cert.residual_pass,
                "lambda_min": cert.lambda_min,
                "local_identifiability_index": cert.identifiability_index,
                "local_certification_flag": cert.local_cert,
                "true_support_flag": cert.true_support,
                "final_round_status": "output_eligible" if output_eligible(cert) else ("residual_only" if cert.residual_pass else "rejected"),
                "final_round": final_round,
                "coefficients": repr(cert.coefficients),
            }
        )
    return rows


def write_policy_outputs(root: Path, pde: str, n_max: int = 8, seed: int = 2026) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    counts, initial, final = run_policy(root, pde, policy="proposed", seed=seed, n_max=n_max)
    out_dir = root / "data" / pde
    out_dir.mkdir(parents=True, exist_ok=True)
    counts.to_csv(out_dir / "candidate_counts_by_round.csv", index=False)
    initial.to_csv(out_dir / "candidate_status_initial.csv", index=False)
    final.to_csv(out_dir / "candidate_status_final.csv", index=False)
    return counts, initial, final


def simulation_metrics(root: Path, pde: str) -> pd.DataFrame:
    config = get_config(pde)
    path = ensure_default_data(root, pde)
    payload = load_field(path)
    clean = get_observed_array(payload, config, noisy=False)
    noisy = get_observed_array(payload, config, noisy=True)
    rel_noise = float(np.linalg.norm(noisy - clean) / max(np.linalg.norm(clean), 1e-12))
    rows = [
        {"pde": pde, "comparison": "noisy_default_vs_clean", "relative_l2": rel_noise},
    ]
    out = pd.DataFrame(rows)
    out.to_csv(root / "data" / pde / "simulation_comparison_metrics.csv", index=False)
    return out
