from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .backbones import CandidateRecord, merge_candidates
from .config import PDEConfig
from .library import build_design_matrix, support_key


@dataclass
class CertificationResult:
    support_key: str
    support: tuple[str, ...]
    residual: float
    epsilon: float
    residual_pass: bool
    lambda_min: float
    identifiability_index: float
    local_cert: bool
    coefficients: dict[str, float]
    true_support: bool


def _fit_support(theta: np.ndarray, target: np.ndarray, term_names: list[str], support: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = [term_names.index(term) for term in support if term in term_names]
    if not idx:
        pred = np.zeros_like(target)
        return np.zeros(0), pred, np.empty((theta.shape[0], 0))
    mat = theta[:, idx]
    coef = np.linalg.lstsq(mat, target, rcond=None)[0]
    pred = mat @ coef
    return coef, pred, mat


def _active_gram(mat: np.ndarray, coef: np.ndarray, epsilon: float, tau0: float = 1e-10, tau_star: float = 1.0) -> tuple[float, float, bool]:
    if mat.shape[1] <= 1:
        return np.nan, np.inf, True
    norms = np.linalg.norm(mat, axis=0)
    if np.any(norms <= 1e-14):
        return 0.0, 0.0, False
    normed = mat / norms[None, :]
    gram = normed.T @ normed
    eigvals = np.linalg.eigvalsh(gram)
    lam = float(np.min(eigvals))
    bar_xi = norms * coef
    ihat = float(np.sqrt(max(lam, 0.0)) * np.linalg.norm(bar_xi) / (2.0 * np.sqrt(max(epsilon, 1e-18))))
    return lam, ihat, bool(lam > tau0 and ihat > tau_star)


def certify(
    payload: dict,
    config: PDEConfig,
    candidates: list[CandidateRecord],
    alpha: float = 0.05,
    epsilon_slack: float = 8.0,
) -> tuple[list[CertificationResult], dict[str, list[CandidateRecord]]]:
    design = build_design_matrix(payload, config, backend="certification", noisy=True)
    theta = design.theta
    target = design.target
    merged = merge_candidates(candidates)
    preliminary = []
    for key, cands in merged.items():
        support = cands[0].support
        coef, pred, mat = _fit_support(theta, target, design.terms, support)
        resid_vec = target - pred
        mse = float(np.mean(resid_vec**2))
        preliminary.append((key, support, coef, pred, mat, mse, resid_vec))
    if not preliminary:
        return [], merged
    best = min(preliminary, key=lambda item: item[5])
    best_sq = best[6] ** 2
    stderr = float(np.std(best_sq) / np.sqrt(max(len(best_sq), 1)))
    # A single calibrated residual scale is used for all supports. The floor
    # prevents deterministic solver-level errors from making epsilon zero.
    epsilon = float(best[5] + epsilon_slack * stderr + 1e-12)
    true_key = support_key(config.true_support)
    results: list[CertificationResult] = []
    for key, support, coef, pred, mat, mse, _ in preliminary:
        residual_pass = mse <= epsilon
        lam, ihat, local_cert = _active_gram(mat, coef, epsilon)
        if not residual_pass:
            lam, ihat, local_cert = np.nan, np.nan, False
        results.append(
            CertificationResult(
                support_key=key,
                support=support,
                residual=mse,
                epsilon=epsilon,
                residual_pass=bool(residual_pass),
                lambda_min=float(lam) if not np.isnan(lam) else np.nan,
                identifiability_index=float(ihat) if not np.isnan(ihat) else np.nan,
                local_cert=bool(local_cert),
                coefficients={term: float(value) for term, value in zip(support, coef)},
                true_support=key == true_key,
            )
        )
    results.sort(key=lambda r: (not r.residual_pass, r.residual, len(r.support)))
    return results, merged


def output_eligible(result: CertificationResult) -> bool:
    return result.residual_pass and (len(result.support) == 1 or result.local_cert)
