from __future__ import annotations

import json
import math
from typing import Iterable

import numpy as np

from pdebench.backbones import CandidateRecord
from pdebench.config import PDEConfig
from pdebench.library import DesignMatrix, canonical_support, support_key, true_coefficients


def _ridge_lstsq(theta: np.ndarray, target: np.ndarray, ridge: float) -> np.ndarray:
    if theta.size == 0:
        return np.zeros(0, dtype=float)
    if ridge <= 0:
        return np.linalg.lstsq(theta, target, rcond=None)[0]
    a = theta.T @ theta + ridge * np.eye(theta.shape[1])
    b = theta.T @ target
    return np.linalg.solve(a, b)


def refit_support(design: DesignMatrix, support: Iterable[str], ridge: float = 1e-6) -> tuple[dict[str, float], float, float]:
    """Least-squares refit on the declared support for comparable final metrics."""
    support_tuple = canonical_support(support)
    term_to_col = {term: idx for idx, term in enumerate(design.terms)}
    active_terms = [term for term in support_tuple if term in term_to_col]
    target = np.asarray(design.target, dtype=float).reshape(-1)
    if not active_terms:
        pred = np.zeros_like(target)
        mse = float(np.mean((target - pred) ** 2))
        var = float(np.var(target))
        r2 = float(1.0 - mse / var) if var > 0 else 0.0
        return {}, mse, r2
    cols = [term_to_col[term] for term in active_terms]
    theta = np.asarray(design.theta, dtype=float)[:, cols]
    coef = _ridge_lstsq(theta, target, ridge)
    pred = theta @ coef
    mse = float(np.mean((target - pred) ** 2))
    var = float(np.var(target))
    r2 = float(1.0 - mse / var) if var > 0 else 0.0
    return {term: float(value) for term, value in zip(active_terms, coef, strict=False)}, mse, r2


def _manuscript_metric_terms(support: Iterable[str], config: PDEConfig) -> set[str]:
    terms = set(canonical_support(support))
    if config.name != "gray_scott":
        return terms

    metric_terms: set[str] = set()
    laplacian_pairs = {
        "u_eq:Delta u": ("u_eq:uxx", "u_eq:uyy"),
        "v_eq:Delta v": ("v_eq:vxx", "v_eq:vyy"),
    }
    paired_terms = {term for pair in laplacian_pairs.values() for term in pair}
    for label, pair in laplacian_pairs.items():
        pair_set = set(pair)
        if pair_set.issubset(terms):
            metric_terms.add(label)
        else:
            metric_terms.update(pair_set & terms)
    metric_terms.update(term for term in terms if term not in paired_terms)
    return metric_terms


def support_counts(support: Iterable[str], config: PDEConfig) -> dict[str, float | int | str]:
    found = _manuscript_metric_terms(support, config)
    truth = _manuscript_metric_terms(config.true_support, config)
    tp = len(found & truth)
    fn = len(truth - found)
    fp = len(found - truth)
    denom = tp + fn + fp
    tpr = float(tp / denom) if denom else 1.0
    if found == truth:
        status = "correct"
    elif not found:
        status = "empty"
    elif truth.issubset(found):
        status = "redundant"
    elif found & truth:
        status = "partial"
    else:
        status = "wrong"
    return {"tp": tp, "fn": fn, "fp": fp, "tpr": tpr, "status": status, "exact_support": int(found == truth)}


def coefficient_errors(coefficients: dict[str, float], config: PDEConfig) -> tuple[float, float]:
    truth = true_coefficients(config)
    abs_err = []
    rel_err = []
    for term, true_value in truth.items():
        estimated = float(coefficients.get(term, 0.0))
        diff = estimated - float(true_value)
        abs_err.append(diff * diff)
        rel_err.append(abs(diff) / max(abs(float(true_value)), 1e-12))
    e_inf = float(max(rel_err)) if rel_err else math.nan
    denom = math.sqrt(sum(float(v) ** 2 for v in truth.values()))
    e_2 = float(math.sqrt(sum(abs_err)) / max(denom, 1e-12)) if abs_err else math.nan
    return e_inf, e_2


def equation_string(coefficients: dict[str, float], support: Iterable[str]) -> str:
    support_tuple = canonical_support(support)
    if not support_tuple:
        return "u_t = 0"
    pieces = []
    for term in support_tuple:
        value = float(coefficients.get(term, 0.0))
        pieces.append(f"{value:+.6g} {term}")
    return "u_t = " + " ".join(pieces).lstrip("+").strip()


def candidate_to_metrics_row(
    *,
    method: str,
    config: PDEConfig,
    design: DesignMatrix,
    support: Iterable[str],
    seed: int,
    noise_level: float,
    noise_seed: int,
    runtime_seconds: float,
    ridge: float = 1e-6,
    extra: dict | None = None,
) -> dict:
    support_tuple = canonical_support(support)
    coefficients, mse, r2 = refit_support(design, support_tuple, ridge=ridge)
    counts = support_counts(support_tuple, config)
    e_inf, e_2 = coefficient_errors(coefficients, config)
    row = {
        "pde": config.name,
        "display_name": config.display_name,
        "method": method,
        "seed": seed,
        "noise_level": noise_level,
        "noise_seed": noise_seed,
        "true_support": support_key(config.true_support),
        "final_support": support_key(support_tuple),
        "status": counts["status"],
        "exact_support": counts["exact_support"],
        "TP": counts["tp"],
        "FN": counts["fn"],
        "FP": counts["fp"],
        "TPR": counts["tpr"],
        "E_inf": e_inf,
        "E_2": e_2,
        "residual_mse": mse,
        "r2": r2,
        "n_terms": len(support_tuple),
        "coefficients": json.dumps(coefficients, sort_keys=True),
        "discovered_equation": equation_string(coefficients, support_tuple),
        "runtime_seconds": runtime_seconds,
    }
    if extra:
        row.update(extra)
    return row


def candidate_record_to_metrics_row(
    *,
    method: str,
    config: PDEConfig,
    design: DesignMatrix,
    candidate: CandidateRecord | None,
    seed: int,
    noise_level: float,
    noise_seed: int,
    runtime_seconds: float,
    ridge: float = 1e-6,
    extra: dict | None = None,
) -> dict:
    support = candidate.support if candidate is not None else tuple()
    row_extra = dict(extra or {})
    if candidate is not None:
        row_extra.setdefault("native_score", candidate.native_score)
        row_extra.setdefault("native_rank", candidate.native_rank)
    return candidate_to_metrics_row(
        method=method,
        config=config,
        design=design,
        support=support,
        seed=seed,
        noise_level=noise_level,
        noise_seed=noise_seed,
        runtime_seconds=runtime_seconds,
        ridge=ridge,
        extra=row_extra,
    )


def summarize_hit_stats(stats: dict, phases: list[str]) -> dict:
    total_iterations = 0
    total_draws = 0
    hit_count = 0
    first_phase = ""
    first_within_phase = -1
    first_global = -1
    stopped_early = False
    for phase in phases:
        phase_stats = stats.get(phase, {}) or {}
        iterations = int(phase_stats.get("iterations", 0) or 0)
        draws = int(phase_stats.get("candidate_draws", 0) or 0)
        total_draws += draws
        phase_hits = int(phase_stats.get("hit_count", 0) or 0)
        hit_count += phase_hits
        if first_global < 0 and phase_stats.get("first_hit_iteration") is not None:
            first_phase = phase
            first_within_phase = int(phase_stats["first_hit_iteration"])
            first_global = total_iterations + first_within_phase
        stopped_early = stopped_early or bool(phase_stats.get("stopped_early", False))
        total_iterations += iterations
    return {
        "hit_true_support_once": int(hit_count > 0),
        "first_hit_phase": first_phase,
        "first_hit_iteration_within_phase": first_within_phase,
        "first_hit_iteration_global": first_global,
        "hit_count": hit_count,
        "total_policy_iterations": total_iterations,
        "total_candidate_draws": total_draws,
        "stopped_early": int(stopped_early),
    }


def hit_row(
    *,
    method: str,
    config: PDEConfig,
    seed: int,
    noise_level: float,
    noise_seed: int,
    final_support: Iterable[str],
    stats: dict,
    phases: list[str],
    runtime_seconds: float,
) -> dict:
    row = {
        "pde": config.name,
        "display_name": config.display_name,
        "method": method,
        "seed": seed,
        "noise_level": noise_level,
        "noise_seed": noise_seed,
        "true_support": support_key(config.true_support),
        "final_support": support_key(final_support),
        "runtime_seconds": runtime_seconds,
    }
    row.update(summarize_hit_stats(stats, phases))
    return row
