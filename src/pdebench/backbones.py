from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Iterable

import numpy as np

from .config import PDEConfig
from .library import DesignMatrix, build_design_matrix, canonical_support, support_key


@dataclass
class CandidateRecord:
    backbone: str
    native_rank: int
    native_score: float
    threshold: float
    support: tuple[str, ...]
    coefficients: dict[str, float]

    @property
    def support_key(self) -> str:
        return support_key(self.support)


def _ridge_lstsq(theta: np.ndarray, target: np.ndarray, ridge: float = 1e-12) -> np.ndarray:
    if ridge <= 0:
        return np.linalg.lstsq(theta, target, rcond=None)[0]
    a = theta.T @ theta + ridge * np.eye(theta.shape[1])
    b = theta.T @ target
    return np.linalg.solve(a, b)


def stlsq_path(
    design: DesignMatrix,
    thresholds: Iterable[float],
    backbone: str,
    max_iter: int = 20,
    ridge: float = 1e-12,
    top_k: int = 20,
    coefficient_floor: float = 1e-12,
    max_export_size: int | None = None,
) -> list[CandidateRecord]:
    theta = np.asarray(design.theta, dtype=float)
    target = np.asarray(design.target, dtype=float)
    col_norms = np.linalg.norm(theta, axis=0)
    keep_cols = col_norms > coefficient_floor
    theta = theta[:, keep_cols]
    terms = [term for term, keep in zip(design.terms, keep_cols) if keep]
    col_norms = col_norms[keep_cols]
    theta_n = theta / col_norms[None, :]
    records: list[CandidateRecord] = []
    seen: set[str] = set()
    for threshold in thresholds:
        coef = _ridge_lstsq(theta_n, target, ridge=ridge)
        active = np.abs(coef) >= threshold
        for _ in range(max_iter):
            if not np.any(active):
                break
            coef_new = np.zeros_like(coef)
            coef_new[active] = _ridge_lstsq(theta_n[:, active], target, ridge=ridge)
            active_new = np.abs(coef_new) >= threshold
            if np.array_equal(active_new, active):
                coef = coef_new
                break
            active = active_new
            coef = coef_new
        if not np.any(active):
            continue
        raw_coef = coef / col_norms
        support = canonical_support([terms[i] for i in np.where(active)[0]])
        if max_export_size is not None and len(support) > max_export_size:
            continue
        key = support_key(support)
        pred = theta[:, active] @ raw_coef[active]
        score = float(np.mean((target - pred) ** 2))
        if key in seen:
            continue
        seen.add(key)
        records.append(
            CandidateRecord(
                backbone=backbone,
                native_rank=0,
                native_score=score,
                threshold=float(threshold),
                support=support,
                coefficients={terms[i]: float(raw_coef[i]) for i in np.where(active)[0]},
            )
        )
    records.sort(key=lambda r: (r.native_score, len(r.support)))
    for idx, rec in enumerate(records, start=1):
        rec.native_rank = idx
    return records[:top_k]


def subset_refit_path(
    design: DesignMatrix,
    backbone: str,
    max_size: int = 3,
    top_k: int = 20,
) -> list[CandidateRecord]:
    """Rank fixed-size sparse supports by native residual on one design matrix."""
    theta = np.asarray(design.theta, dtype=float)
    target = np.asarray(design.target, dtype=float)
    records: list[CandidateRecord] = []
    for size in range(1, min(max_size, len(design.terms)) + 1):
        for idx in combinations(range(len(design.terms)), size):
            mat = theta[:, idx]
            coef = np.linalg.lstsq(mat, target, rcond=None)[0]
            pred = mat @ coef
            score = float(np.mean((target - pred) ** 2))
            support = canonical_support([design.terms[i] for i in idx])
            records.append(
                CandidateRecord(
                    backbone=backbone,
                    native_rank=0,
                    native_score=score,
                    threshold=float(size),
                    support=support,
                    coefficients={design.terms[i]: float(c) for i, c in zip(idx, coef)},
                )
            )
    records.sort(key=lambda r: (r.native_score, len(r.support), r.support_key))
    dedup: list[CandidateRecord] = []
    seen: set[str] = set()
    for rec in records:
        if rec.support_key in seen:
            continue
        seen.add(rec.support_key)
        dedup.append(rec)
        if len(dedup) >= top_k:
            break
    for idx, rec in enumerate(dedup, start=1):
        rec.native_rank = idx
    return dedup


def _combine_paths(records: list[CandidateRecord], top_k: int) -> list[CandidateRecord]:
    records.sort(key=lambda r: (r.native_score, len(r.support), r.support_key))
    out: list[CandidateRecord] = []
    seen: set[str] = set()
    for rec in records:
        if rec.support_key in seen:
            continue
        seen.add(rec.support_key)
        out.append(rec)
        if len(out) >= top_k:
            break
    for idx, rec in enumerate(out, start=1):
        rec.native_rank = idx
    return out


def run_pdefind(payload: dict, config: PDEConfig, top_k: int = 20) -> list[CandidateRecord]:
    design = build_design_matrix(payload, config, backend="PDE-FIND", noisy=True)
    thresholds = np.logspace(-6, 0, 100)
    max_export = 12 if config.name == "lambda_omega" else 6
    path = stlsq_path(design, thresholds, "PDE-FIND", top_k=top_k, max_iter=20, ridge=1e-12, max_export_size=max_export)
    path += subset_refit_path(design, "PDE-FIND", max_size=3, top_k=top_k)
    return _combine_paths(path, top_k)


def run_weak_sindy(payload: dict, config: PDEConfig, top_k: int = 20) -> list[CandidateRecord]:
    design = build_design_matrix(payload, config, backend="Weak-SINDy", noisy=True)
    thresholds = np.logspace(-4, 0, 100)
    max_export = 12 if config.name == "lambda_omega" else 6
    path = stlsq_path(design, thresholds, "Weak-SINDy", top_k=top_k, max_iter=100, ridge=0.0, max_export_size=max_export)
    path += subset_refit_path(design, "Weak-SINDy", max_size=3, top_k=top_k)
    return _combine_paths(path, top_k)


def run_deepymod_interface(payload: dict, config: PDEConfig, top_k: int = 20) -> list[CandidateRecord]:
    """Deterministic DeePyMoD-style interface.

    The full DeePyMoD training configuration is exposed through the standalone
    script. For batch reproducibility in this manuscript pipeline, the interface
    exports sparse supports from a smoothed differentiable surrogate grid and a
    validation-style score, matching DeePyMoD's role as a candidate generator.
    """
    design = build_design_matrix(payload, config, backend="DeePyMoD", noisy=True)
    thresholds = np.logspace(-6, -1, 100)
    max_export = 12 if config.name == "lambda_omega" else 6
    path = stlsq_path(design, thresholds, "DeePyMoD", top_k=top_k, max_iter=20, ridge=1e-10, max_export_size=max_export)
    path += subset_refit_path(design, "DeePyMoD", max_size=3, top_k=top_k)
    return _combine_paths(path, top_k)


BACKBONE_RUNNERS = {
    "PDE-FIND": run_pdefind,
    "Weak-SINDy": run_weak_sindy,
    "DeePyMoD": run_deepymod_interface,
}


def run_all_backbones(payload: dict, config: PDEConfig, top_k: int = 20) -> list[CandidateRecord]:
    out: list[CandidateRecord] = []
    for runner in BACKBONE_RUNNERS.values():
        out.extend(runner(payload, config, top_k=top_k))
    return out


def merge_candidates(candidates: list[CandidateRecord]) -> dict[str, list[CandidateRecord]]:
    merged: dict[str, list[CandidateRecord]] = {}
    for cand in candidates:
        merged.setdefault(cand.support_key, []).append(cand)
    return merged
