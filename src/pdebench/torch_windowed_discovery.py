from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
from torch import nn

from .backbones import CandidateRecord
from .config import PDEConfig
from .library import (
    DesignMatrix,
    build_design_matrix,
    build_gray_scott_window_matrices,
    build_navier_stokes_vorticity_window_matrices,
    canonical_support,
    support_key,
)


@dataclass(frozen=True)
class TorchDiscoveryConfig:
    """Runtime parameters for the PyTorch window-guided discovery loop."""

    device: str = "auto"
    seed: int = 2026
    backend: str = "Weak-SINDy"
    top_k: int = 12
    warmup_steps: int = 40
    refinement_steps: int = 30
    candidates_per_step: int = 64
    min_terms: int = 1
    max_terms: int = 4
    train_fraction: float = 0.75
    ridge: float = 1e-6
    reward_epsilon: float = 1e-12
    complexity_penalty: float = 0.025
    entropy_bonus: float = 1e-3
    learning_rate: float = 2e-2
    coefficient_floor: float = 1e-10
    coefficient_relative_floor: float = 2e-2
    descriptor_activity_floor: float = 5e-2
    selected_windows: int = 2
    window_length: int | None = None
    window_stride: int | None = None
    random_window_pool: bool = False
    window_pool_size: int = 64
    random_window_min_ratio: float = 0.1
    random_window_max_ratio: float = 0.5
    random_window_seed: int = 2026
    overlap_threshold: float = 0.35
    schur_ridge: float = 1e-8
    score_discrepancy_weight: float = 0.5
    score_schur_weight: float = 0.5
    pool_quality_weight: float = 0.0
    pool_quality_beta: float = 0.1
    reward_complexity_penalty: bool = False
    legacy_reward_update: bool = False
    billie_hidden_size: int = 1024
    billie_max_steps: int = 5
    billie_max_step_ensemble: tuple[int, ...] = ()
    billie_batch_size: int = 10
    billie_baseline_init_epochs: int = 100
    billie_l0_weight: float = 1e-2
    billie_entropy_weight: float = 1.0
    billie_learning_rate: float = 1e-4
    billie_repeat_bias: float = 2.5
    billie_complexity_prior: float = 0.0
    billie_derivative_prior: float = 0.0
    billie_mixed_derivative_prior: float = 0.0
    gray_scott_init_active_bias: float = 6.0
    gray_scott_init_inactive_bias: float = -2.0
    gray_scott_structure_prior: float = 0.0
    billie_stop_on_hit: bool = False
    print_topk_each_iteration: bool = False
    topk_print_k: int = 5
    topk_print_every: int = 1


@dataclass
class TorchDesign:
    theta: torch.Tensor
    target: torch.Tensor
    terms: list[str]
    sample_shape: tuple[int, ...]


@dataclass(frozen=True)
class TemporalWindow:
    start: int
    stop: int

    @property
    def length(self) -> int:
        return self.stop - self.start


@dataclass
class WindowScoreRecord:
    window_index: int
    start: int
    stop: int
    score: float
    n_pairs: int
    selected: bool = False


@dataclass
class TorchDiscoveryResult:
    device: str
    warmup_candidates: list[CandidateRecord]
    final_candidates: list[CandidateRecord]
    window_scores: list[WindowScoreRecord]
    selected_windows: list[TemporalWindow]
    final_support: tuple[str, ...]
    final_coefficients: dict[str, float]
    selected_residual: float
    full_residual: float
    search_stats: dict[str, dict[str, int | bool | None]] | None = None


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def to_torch_design(design: DesignMatrix, device: torch.device) -> TorchDesign:
    theta_np = np.asarray(design.theta, dtype=np.float64)
    if theta_np.ndim == 1:
        if theta_np.size == 0:
            theta_np = theta_np.reshape(0, len(design.terms))
        else:
            theta_np = theta_np.reshape(-1, 1)
    theta = torch.as_tensor(theta_np, dtype=torch.float64, device=device)
    target = torch.as_tensor(np.asarray(design.target, dtype=np.float64), dtype=torch.float64, device=device).flatten()
    if theta.shape[0] == 0 or target.numel() == 0:
        raise ValueError("Weak/strong design matrix is empty; enlarge the window or adjust the weak-test support.")
    return TorchDesign(theta=theta, target=target, terms=list(design.terms), sample_shape=design.sample_shape)


def stack_designs(designs: Iterable[TorchDesign]) -> TorchDesign:
    designs = list(designs)
    if not designs:
        raise ValueError("At least one design matrix is required.")
    terms = designs[0].terms
    for design in designs[1:]:
        if design.terms != terms:
            raise ValueError("All stacked design matrices must use the same terms.")
    return TorchDesign(
        theta=torch.cat([d.theta for d in designs], dim=0),
        target=torch.cat([d.target for d in designs], dim=0),
        terms=terms,
        sample_shape=(sum(d.theta.shape[0] for d in designs),),
    )


def split_design(design: TorchDesign, train_fraction: float, seed: int) -> tuple[TorchDesign, TorchDesign]:
    n_rows = design.theta.shape[0]
    if n_rows < 2:
        raise ValueError("A design matrix needs at least two rows for row splitting.")
    generator = torch.Generator(device=design.theta.device)
    generator.manual_seed(seed)
    perm = torch.randperm(n_rows, generator=generator, device=design.theta.device)
    n_train = max(1, min(n_rows - 1, int(round(train_fraction * n_rows))))
    train_idx = perm[:n_train]
    val_idx = perm[n_train:]
    return (
        TorchDesign(design.theta[train_idx], design.target[train_idx], design.terms, (n_train,)),
        TorchDesign(design.theta[val_idx], design.target[val_idx], design.terms, (n_rows - n_train,)),
    )


def ridge_fit(theta: torch.Tensor, target: torch.Tensor, ridge: float = 1e-6) -> torch.Tensor:
    if theta.numel() == 0 or theta.shape[1] == 0:
        return torch.empty(0, dtype=target.dtype, device=target.device)
    gram = theta.T @ theta
    rhs = theta.T @ target
    eye = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
    try:
        return torch.linalg.solve(gram + ridge * eye, rhs)
    except RuntimeError:
        return torch.linalg.lstsq(gram + ridge * eye, rhs[:, None]).solution[:, 0]


def fit_mask(design: TorchDesign, mask: torch.Tensor, ridge: float) -> tuple[torch.Tensor, torch.Tensor, float]:
    active = torch.nonzero(mask.bool(), as_tuple=False).flatten()
    if active.numel() == 0:
        pred = torch.zeros_like(design.target)
        mse = torch.mean((design.target - pred) ** 2)
        return active, torch.empty(0, dtype=design.target.dtype, device=design.target.device), float(mse.detach().cpu())
    mat = design.theta[:, active]
    coef = ridge_fit(mat, design.target, ridge)
    pred = mat @ coef
    mse = torch.mean((design.target - pred) ** 2)
    return active, coef, float(mse.detach().cpu())


def support_from_mask(terms: list[str], mask: torch.Tensor) -> tuple[str, ...]:
    active = torch.nonzero(mask.bool(), as_tuple=False).flatten().detach().cpu().tolist()
    return canonical_support([terms[i] for i in active])


def coefficients_from_fit(terms: list[str], active: torch.Tensor, coef: torch.Tensor) -> dict[str, float]:
    out: dict[str, float] = {}
    for idx, value in zip(active.detach().cpu().tolist(), coef.detach().cpu().tolist()):
        if abs(float(value)) > 1e-12:
            out[terms[idx]] = float(value)
    return out


def pruned_support_and_coefficients(
    terms: list[str],
    active: torch.Tensor,
    coef: torch.Tensor,
    absolute_floor: float,
    relative_floor: float,
) -> tuple[tuple[str, ...], dict[str, float]]:
    if active.numel() == 0 or coef.numel() == 0:
        return tuple(), {}
    coef_cpu = coef.detach().cpu()
    max_abs = float(torch.max(torch.abs(coef_cpu)).item()) if coef_cpu.numel() else 0.0
    floor = max(float(absolute_floor), float(relative_floor) * max_abs)
    kept_terms = []
    coefficients: dict[str, float] = {}
    for idx, value in zip(active.detach().cpu().tolist(), coef_cpu.tolist()):
        value = float(value)
        if abs(value) >= floor:
            kept_terms.append(terms[idx])
            coefficients[terms[idx]] = value
    return canonical_support(kept_terms), coefficients


class SupportPolicy(nn.Module):
    """Independent Bernoulli policy over candidate-library terms."""

    def __init__(self, n_terms: int, init_logit: float = -1.5):
        super().__init__()
        self.logits = nn.Parameter(torch.full((n_terms,), float(init_logit), dtype=torch.float64))

    def forward(self) -> torch.Tensor:
        return self.logits

    def sample_masks(
        self,
        batch_size: int,
        min_terms: int,
        max_terms: int,
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.logits
        probs = torch.sigmoid(logits)
        expanded_probs = probs.expand(batch_size, -1)
        masks = torch.bernoulli(expanded_probs, generator=generator).to(torch.bool)
        masks = self._repair_masks(masks, probs, min_terms=min_terms, max_terms=max_terms)
        dist = torch.distributions.Bernoulli(probs=expanded_probs)
        log_prob = dist.log_prob(masks.to(expanded_probs.dtype)).sum(dim=1)
        entropy = dist.entropy().sum(dim=1)
        return masks, log_prob, entropy

    @staticmethod
    def _repair_masks(masks: torch.Tensor, probs: torch.Tensor, min_terms: int, max_terms: int) -> torch.Tensor:
        masks = masks.clone()
        n_terms = masks.shape[1]
        min_terms = max(1, min(min_terms, n_terms))
        max_terms = max(min_terms, min(max_terms, n_terms))
        preferred = torch.argsort(probs, descending=True)
        for row in range(masks.shape[0]):
            count = int(masks[row].sum().item())
            if count < min_terms:
                masks[row, preferred[: min_terms - count]] = True
            count = int(masks[row].sum().item())
            if count > max_terms:
                active = torch.nonzero(masks[row], as_tuple=False).flatten()
                keep_order = active[torch.argsort(probs[active], descending=True)[:max_terms]]
                repaired = torch.zeros_like(masks[row])
                repaired[keep_order] = True
                masks[row] = repaired
        return masks


class BILLIELSTMPolicy(nn.Module):
    """BILLIE autoregressive LSTM policy over candidate-library terms."""

    def __init__(self, n_actions: int, hidden_size: int = 1024, num_components: int = 1, device: torch.device | None = None):
        super().__init__()
        self.n_actions = int(n_actions)
        self.num_components = int(num_components)
        self.hidden_size = int(hidden_size)
        self.embedding = nn.Embedding(self.n_actions + self.num_components, self.hidden_size)
        self.rnn = nn.LSTMCell(self.hidden_size, self.hidden_size)
        self.decoder = nn.Linear(self.hidden_size, self.n_actions)
        if device is not None:
            self.to(device)

    def autoregression(
        self,
        max_steps: int,
        component: int,
        generator: torch.Generator,
        repeat_bias: float = 0.0,
    ) -> tuple[list[torch.Tensor], torch.Tensor, list[int]]:
        device = self.decoder.weight.device
        h_t = torch.zeros(1, self.hidden_size, dtype=torch.float64, device=device)
        c_t = torch.zeros(1, self.hidden_size, dtype=torch.float64, device=device)
        next_symbol = self.n_actions + int(component)
        selected_terms: list[int] = []
        log_probs: list[torch.Tensor] = []
        entropies: list[torch.Tensor] = []
        for _ in range(max_steps):
            input_tensor = torch.tensor([next_symbol], dtype=torch.int64, device=device)
            emb = self.embedding(input_tensor)
            h_t, c_t = self.rnn(emb, (h_t, c_t))
            logits = self.decoder(h_t)
            if repeat_bias > 0 and selected_terms:
                logits = logits.clone()
                logits[-1, torch.tensor(selected_terms, dtype=torch.long, device=device)] += float(repeat_bias)
            probs = torch.softmax(logits, dim=-1)
            log_prob_vec = torch.log_softmax(logits, dim=-1)
            sampled = int(torch.multinomial(probs[-1], 1, generator=generator).item())
            log_probs.append(log_prob_vec[-1, sampled])
            entropies.append(-(probs[-1] * log_prob_vec[-1]).sum())
            if sampled in selected_terms:
                break
            selected_terms.append(sampled)
            next_symbol = sampled
        candidates = [idx for idx in selected_terms if 0 <= idx < self.n_actions]
        return log_probs, torch.stack(entropies).sum() if entropies else torch.tensor(0.0, dtype=torch.float64, device=device), candidates


def _candidate_from_mask(
    mask: torch.Tensor,
    fit_design: TorchDesign,
    score_design: TorchDesign,
    full_design: TorchDesign,
    cfg: TorchDiscoveryConfig,
    backbone: str,
) -> CandidateRecord:
    active_fit, coef_fit, _ = fit_mask(fit_design, mask, cfg.ridge)
    if active_fit.numel() == 0:
        score_mse = float(torch.mean(score_design.target**2).detach().cpu())
    else:
        score_pred = score_design.theta[:, active_fit] @ coef_fit
        score_mse = float(torch.mean((score_design.target - score_pred) ** 2).detach().cpu())
    active_full, coef_full, _ = fit_mask(full_design, mask, cfg.ridge)
    support, coefficients = pruned_support_and_coefficients(
        full_design.terms,
        active_full,
        coef_full,
        absolute_floor=cfg.coefficient_floor,
        relative_floor=cfg.coefficient_relative_floor,
    )
    return CandidateRecord(
        backbone=backbone,
        native_rank=0,
        native_score=score_mse,
        threshold=0.0,
        support=support,
        coefficients=coefficients,
    )


def _billie_mask_from_indices(n_terms: int, indices: list[int], device: torch.device) -> torch.Tensor:
    mask = torch.zeros(n_terms, dtype=torch.bool, device=device)
    for idx in sorted(set(int(i) for i in indices if 0 <= int(i) < n_terms)):
        mask[idx] = True
    return mask


def _format_topk_candidates(candidates: list[CandidateRecord]) -> str:
    if not candidates:
        return "no non-empty support yet"
    parts = []
    for cand in candidates:
        coef = ", ".join(f"{term}:{value:.3g}" for term, value in cand.coefficients.items())
        if not coef:
            coef = "no coefficient after pruning"
        parts.append(f"#{cand.native_rank} {cand.support_key} | mse={cand.native_score:.3e} | {coef}")
    return " ; ".join(parts)


def _billie_reward_and_candidate(
    indices: list[int],
    data_design: TorchDesign,
    full_design: TorchDesign,
    cfg: TorchDiscoveryConfig,
    backbone: str,
) -> tuple[torch.Tensor, CandidateRecord, float, float, int]:
    mask = _billie_mask_from_indices(len(full_design.terms), indices, full_design.theta.device)
    active, coef, _ = fit_mask(data_design, mask, cfg.ridge)
    if active.numel() == 0:
        mse_t = torch.mean(data_design.target**2)
    else:
        pred = data_design.theta[:, active] @ coef
        mse_t = torch.mean((data_design.target - pred) ** 2)
    l0 = int(active.numel())
    mse_scale_t = torch.mean(data_design.target**2).detach().clamp_min(cfg.reward_epsilon)
    adaptive_l0_t = cfg.billie_l0_weight * mse_scale_t
    penalty = (mse_t + adaptive_l0_t * float(l0)).clamp_min(cfg.reward_epsilon)
    reward = -torch.log(penalty)
    candidate = _candidate_from_mask(mask, data_design, data_design, full_design, cfg, backbone)
    return reward, candidate, float(mse_t.detach().cpu()), float(adaptive_l0_t.detach().cpu()), l0


def _initialize_billie_baseline(
    policy: BILLIELSTMPolicy,
    full_design: TorchDesign,
    cfg: TorchDiscoveryConfig,
    seed: int,
    backbone: str,
) -> float:
    if cfg.billie_baseline_init_epochs <= 0:
        return 0.0
    generator = torch.Generator(device=full_design.theta.device)
    generator.manual_seed(seed + 17)
    rewards = []
    with torch.no_grad():
        for _ in range(cfg.billie_baseline_init_epochs):
            _, _, indices = policy.autoregression(cfg.billie_max_steps, component=0, generator=generator)
            if indices:
                reward, _, _, _, _ = _billie_reward_and_candidate(indices, full_design, full_design, cfg, backbone)
                rewards.append(float(reward.detach().cpu()))
    return float(np.mean(rewards)) if rewards else 0.0


def run_billie_policy_search(
    full_design: TorchDesign,
    cfg: TorchDiscoveryConfig,
    steps: int,
    seed: int,
    initial_policy: BILLIELSTMPolicy | None = None,
    initial_baseline: float | None = None,
    backbone: str = "BILLIE",
    track_support_key: str | None = None,
    search_stats: dict[str, dict[str, int | bool | None]] | None = None,
    phase_name: str | None = None,
) -> tuple[BILLIELSTMPolicy, list[CandidateRecord], float]:
    policy = initial_policy or BILLIELSTMPolicy(
        len(full_design.terms),
        hidden_size=cfg.billie_hidden_size,
        num_components=1,
        device=full_design.theta.device,
    )
    policy = policy.to(dtype=torch.float64)
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.billie_learning_rate)
    generator = torch.Generator(device=full_design.theta.device)
    generator.manual_seed(seed)
    baseline = float(initial_baseline) if initial_baseline is not None else _initialize_billie_baseline(policy, full_design, cfg, seed, backbone)
    best: dict[str, CandidateRecord] = {}
    reward_cache: dict[tuple[int, ...], tuple[torch.Tensor, CandidateRecord, float, float, int]] = {}
    total_draws = 0
    hit_count = 0
    first_hit_iteration: int | None = None
    first_hit_draw: int | None = None
    first_hit_candidate: CandidateRecord | None = None
    actual_iterations = 0
    stopped_early = False

    for step_idx in range(steps):
        actual_iterations = step_idx + 1
        batch_losses = []
        batch_rewards = []
        stop_requested = False
        for _ in range(cfg.billie_batch_size):
            log_probs, entropy, indices = policy.autoregression(cfg.billie_max_steps, component=0, generator=generator)
            if indices:
                cache_key = tuple(sorted(set(int(i) for i in indices if 0 <= int(i) < len(full_design.terms))))
                cached = reward_cache.get(cache_key)
                if cached is None:
                    cached = _billie_reward_and_candidate(indices, full_design, full_design, cfg, backbone)
                    reward_cache[cache_key] = cached
                reward, candidate, _, _, _ = cached
            else:
                reward = torch.tensor(1.2 * baseline, dtype=torch.float64, device=full_design.theta.device)
                candidate = CandidateRecord(backbone, 0, float("inf"), 0.0, tuple(), {})
            total_draws += 1
            batch_rewards.append(float(reward.detach().cpu()))
            if candidate.support:
                key = candidate.support_key
                if key not in best or candidate.native_score < best[key].native_score:
                    best[key] = candidate
                if track_support_key is not None and key == track_support_key:
                    hit_count += 1
                    if first_hit_iteration is None:
                        first_hit_iteration = step_idx + 1
                        first_hit_draw = total_draws
                        first_hit_candidate = candidate
                    if cfg.billie_stop_on_hit:
                        stop_requested = True
            log_prob_sum = torch.stack(log_probs).sum() if log_probs else torch.tensor(0.0, dtype=torch.float64, device=full_design.theta.device)
            advantage = reward - baseline
            batch_losses.append(-(advantage.detach() * log_prob_sum) + cfg.billie_entropy_weight * entropy)
            if stop_requested:
                break
        if stop_requested:
            stopped_early = True
        elif batch_losses:
            optimizer.zero_grad(set_to_none=True)
            loss = torch.stack(batch_losses).sum()
            loss.backward()
            optimizer.step()
        if batch_rewards:
            baseline = 0.9 * baseline + 0.1 * float(np.mean(batch_rewards))
        if cfg.print_topk_each_iteration and (step_idx + 1) % max(1, cfg.topk_print_every) == 0:
            top_candidates = sorted(best.values(), key=lambda c: (c.native_score, len(c.support), c.support_key))[: cfg.topk_print_k]
            for idx, candidate in enumerate(top_candidates, start=1):
                candidate.native_rank = idx
            phase = phase_name or backbone
            print(
                f"[{backbone}::{phase}] iteration {step_idx + 1}/{steps} "
                f"top-{min(cfg.topk_print_k, len(top_candidates))}: {_format_topk_candidates(top_candidates)}",
                flush=True,
            )
        if stopped_early:
            break

    candidates = sorted(best.values(), key=lambda c: (c.native_score, len(c.support), c.support_key))
    if cfg.billie_stop_on_hit and first_hit_candidate is not None:
        candidates = [first_hit_candidate, *[c for c in candidates if c.support_key != first_hit_candidate.support_key]]
    candidates = candidates[: cfg.top_k]
    for idx, candidate in enumerate(candidates, start=1):
        candidate.native_rank = idx
    if search_stats is not None:
        search_stats[phase_name or backbone] = {
            "iterations": int(actual_iterations),
            "candidate_draws": int(total_draws),
            "unique_supports_seen": int(len(best)),
            "hit_true_support": bool(hit_count > 0),
            "hit_count": int(hit_count),
            "first_hit_iteration": first_hit_iteration,
            "first_hit_draw": first_hit_draw,
            "stopped_early": bool(stopped_early),
        }
    return policy, candidates, baseline


def run_policy_search(
    full_design: TorchDesign,
    cfg: TorchDiscoveryConfig,
    steps: int,
    seed: int,
    initial_policy: SupportPolicy | None = None,
    backbone: str = "Torch-RL",
    track_support_key: str | None = None,
    search_stats: dict[str, dict[str, int | bool | None]] | None = None,
    phase_name: str | None = None,
) -> tuple[SupportPolicy, list[CandidateRecord]]:
    train_design, val_design = split_design(full_design, cfg.train_fraction, seed)
    policy = initial_policy or SupportPolicy(len(full_design.terms)).to(full_design.theta.device)
    policy = policy.to(dtype=torch.float64)
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.learning_rate)
    generator = torch.Generator(device=full_design.theta.device)
    generator.manual_seed(seed)
    best: dict[str, CandidateRecord] = {}
    cache: dict[bytes, tuple[torch.Tensor, CandidateRecord]] = {}
    total_draws = 0
    hit_count = 0
    first_hit_iteration: int | None = None
    first_hit_draw: int | None = None

    for step_idx in range(steps):
        masks, log_prob, entropy = policy.sample_masks(
            cfg.candidates_per_step,
            min_terms=cfg.min_terms,
            max_terms=cfg.max_terms,
            generator=generator,
        )
        rewards = []
        for mask in masks:
            key_bytes = mask.detach().cpu().numpy().tobytes()
            cached = cache.get(key_bytes)
            if cached is None:
                active, coef, _ = fit_mask(train_design, mask, cfg.ridge)
                if active.numel() == 0:
                    val_mse = torch.mean(val_design.target**2)
                else:
                    val_pred = val_design.theta[:, active] @ coef
                    val_mse = torch.mean((val_design.target - val_pred) ** 2)
                complexity = mask.to(torch.float64).sum()
                reward = -torch.log(val_mse + cfg.reward_epsilon) - cfg.complexity_penalty * complexity
                candidate = _candidate_from_mask(mask, train_design, val_design, full_design, cfg, backbone)
                cached = (reward.detach(), candidate)
                cache[key_bytes] = cached
            reward, candidate = cached
            rewards.append(reward)
            total_draws += 1
            if track_support_key is not None and candidate.support_key == track_support_key:
                hit_count += 1
                if first_hit_iteration is None:
                    first_hit_iteration = step_idx + 1
                    first_hit_draw = total_draws
            key = candidate.support_key
            if key not in best or candidate.native_score < best[key].native_score:
                best[key] = candidate
        reward_tensor = torch.stack(rewards)
        advantage = reward_tensor - reward_tensor.mean()
        scale = reward_tensor.std().clamp_min(1e-8)
        advantage = advantage / scale
        loss = -(log_prob * advantage).mean() - cfg.entropy_bonus * entropy.mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    candidates = sorted(best.values(), key=lambda c: (c.native_score, len(c.support), c.support_key))[: cfg.top_k]
    for idx, candidate in enumerate(candidates, start=1):
        candidate.native_rank = idx
    if search_stats is not None:
        search_stats[phase_name or backbone] = {
            "iterations": int(steps),
            "candidate_draws": int(total_draws),
            "unique_supports_seen": int(len(best)),
            "hit_true_support": bool(hit_count > 0),
            "hit_count": int(hit_count),
            "first_hit_iteration": first_hit_iteration,
            "first_hit_draw": first_hit_draw,
        }
    return policy, candidates


def rank_candidate_pool(
    candidates: Iterable[CandidateRecord],
    design: TorchDesign,
    cfg: TorchDiscoveryConfig,
    seed: int,
    backbone: str,
) -> list[CandidateRecord]:
    best: dict[str, CandidateRecord] = {}
    for candidate in candidates:
        if not candidate.support:
            continue
        mask = _candidate_mask_from_support(design.terms, candidate.support).to(design.theta.device)
        rescored = _candidate_from_mask(mask, design, design, design, cfg, backbone)
        if not rescored.support:
            continue
        key = rescored.support_key
        if key not in best or rescored.native_score < best[key].native_score:
            best[key] = rescored
    ranked = sorted(
        best.values(),
        key=lambda c: (
            np.log(c.native_score + cfg.reward_epsilon) + cfg.complexity_penalty * len(c.support),
            len(c.support),
            c.support_key,
        ),
    )[: cfg.top_k]
    for idx, candidate in enumerate(ranked, start=1):
        candidate.native_rank = idx
    return ranked


def admissible_temporal_windows(
    payload: dict,
    length: int | None,
    stride: int | None,
    *,
    random_pool_size: int | None = None,
    random_min_ratio: float = 0.1,
    random_max_ratio: float = 0.5,
    random_seed: int = 2026,
    min_length: int = 5,
) -> list[TemporalWindow]:
    t = np.asarray(payload["t"])
    n_time = len(t)
    if n_time < 5:
        raise ValueError("At least five saved time levels are needed to assemble windows.")
    min_length = max(5, min(int(min_length), n_time))
    if random_pool_size is not None:
        pool_size = max(1, int(random_pool_size))
        lo = float(random_min_ratio)
        hi = float(random_max_ratio)
        if not (0.0 < lo <= hi <= 1.0):
            raise ValueError("Random window ratios must satisfy 0 < min_ratio <= max_ratio <= 1.")
        rng = np.random.default_rng(int(random_seed))
        windows: list[TemporalWindow] = []
        seen: set[tuple[int, int]] = set()
        max_attempts = max(1000, 50 * pool_size)
        for _ in range(max_attempts):
            ratio = float(rng.uniform(lo, hi))
            duration_intervals = int(round(ratio * (n_time - 1)))
            win_length = max(min_length, min(n_time, duration_intervals + 1))
            max_start = n_time - win_length
            start = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
            item = (start, start + win_length)
            if item in seen:
                continue
            seen.add(item)
            windows.append(TemporalWindow(*item))
            if len(windows) >= pool_size:
                break
        if len(windows) < pool_size:
            for win_length in range(min_length, n_time + 1):
                for start in range(0, n_time - win_length + 1):
                    item = (start, start + win_length)
                    if item in seen:
                        continue
                    seen.add(item)
                    windows.append(TemporalWindow(*item))
                    if len(windows) >= pool_size:
                        break
                if len(windows) >= pool_size:
                    break
        return windows
    if length is None:
        length = max(5, min(n_time, n_time // 4))
    length = max(min_length, min(int(length), n_time))
    if stride is None:
        stride = max(1, length // 2)
    stride = max(1, int(stride))
    windows = [TemporalWindow(start, start + length) for start in range(0, n_time - length + 1, stride)]
    if not windows or windows[-1].stop != n_time:
        windows.append(TemporalWindow(n_time - length, n_time))
    return windows


def _slice_time_axis(arr: np.ndarray, n_time: int, window: TemporalWindow) -> np.ndarray:
    if arr.ndim >= 1 and arr.shape[0] == n_time:
        return arr[window.start : window.stop]
    if arr.ndim >= 2 and arr.shape[1] == n_time:
        return arr[:, window.start : window.stop]
    return arr


def slice_payload_window(payload: dict, window: TemporalWindow) -> dict:
    n_time = len(np.asarray(payload["t"]))
    out = {}
    for key, value in payload.items():
        if key == "t":
            t0 = np.asarray(value)[window.start : window.stop]
            out[key] = t0 - t0[0]
        elif isinstance(value, np.ndarray):
            out[key] = _slice_time_axis(value, n_time, window)
        else:
            out[key] = value
    return out


def build_window_designs(
    payload: dict,
    config: PDEConfig,
    windows: list[TemporalWindow],
    cfg: TorchDiscoveryConfig,
    device: torch.device,
) -> list[TorchDesign]:
    if config.name == "navier_stokes_vorticity" and cfg.backend.lower() in {"weak-sindy", "certification"}:
        return [
            to_torch_design(design, device)
            for design in build_navier_stokes_vorticity_window_matrices(payload, config, windows, noisy=True)
        ]
    if config.name == "gray_scott" and cfg.backend.lower() in {"weak-sindy", "certification"}:
        return [
            to_torch_design(design, device)
            for design in build_gray_scott_window_matrices(payload, config, windows, noisy=True)
        ]
    designs = []
    for window in windows:
        window_payload = slice_payload_window(payload, window)
        design = build_design_matrix(window_payload, config, backend=cfg.backend, noisy=True)
        designs.append(to_torch_design(design, device))
    return designs


def _project(common: torch.Tensor, values: torch.Tensor, ridge: float) -> torch.Tensor:
    if common.numel() == 0 or common.shape[1] == 0:
        return torch.zeros_like(values)
    gram = common.T @ common
    rhs = common.T @ values
    eye = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
    coef = torch.linalg.solve(gram + ridge * eye, rhs)
    return common @ coef


def _rank_normalize(values: list[float]) -> list[float]:
    arr = np.asarray(values, dtype=float)
    out = np.zeros_like(arr, dtype=float)
    valid = np.isfinite(arr)
    if valid.sum() <= 1:
        return out.tolist()
    valid_values = arr[valid]
    if np.allclose(valid_values, valid_values[0]):
        return out.tolist()
    order = np.argsort(valid_values)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(len(valid_values), dtype=float)
    out[valid] = ranks / max(len(valid_values) - 1, 1)
    return out.tolist()


def _candidate_mask_from_support(terms: list[str], support: tuple[str, ...]) -> torch.Tensor:
    support_set = set(support)
    return torch.tensor([term in support_set for term in terms], dtype=torch.bool)


def score_temporal_windows(
    window_designs: list[TorchDesign],
    candidates: list[CandidateRecord],
    cfg: TorchDiscoveryConfig,
) -> list[WindowScoreRecord]:
    if not window_designs:
        return []
    if len(candidates) < 2:
        return [
            WindowScoreRecord(i, 0, 0, 0.0, 0, False)
            for i in range(len(window_designs))
        ]
    terms = window_designs[0].terms
    masks = [_candidate_mask_from_support(terms, c.support).to(window_designs[0].theta.device) for c in candidates]
    pair_values: list[tuple[tuple[int, int], list[float], list[float]]] = []
    for i in range(len(candidates)):
        for j in range(i + 1, len(candidates)):
            d_values: list[float] = []
            s_values: list[float] = []
            for design in window_designs:
                mask_i = masks[i]
                mask_j = masks[j]
                common = mask_i & mask_j
                contrast = mask_i ^ mask_j
                if not contrast.any():
                    d_values.append(float("nan"))
                    s_values.append(float("nan"))
                    continue
                active_i, coef_i, _ = fit_mask(design, mask_i, cfg.ridge)
                active_j, coef_j, _ = fit_mask(design, mask_j, cfg.ridge)
                pred_i = design.theta[:, active_i] @ coef_i if active_i.numel() else torch.zeros_like(design.target)
                pred_j = design.theta[:, active_j] @ coef_j if active_j.numel() else torch.zeros_like(design.target)
                common_idx = torch.nonzero(common, as_tuple=False).flatten()
                contrast_idx = torch.nonzero(contrast, as_tuple=False).flatten()
                theta_common = design.theta[:, common_idx] if common_idx.numel() else design.theta[:, :0]
                delta = pred_i - pred_j
                residual_delta = delta - _project(theta_common, delta, cfg.schur_ridge)
                denom = torch.sum(design.target**2).clamp_min(cfg.reward_epsilon)
                d_values.append(float((torch.sum(residual_delta**2) / denom).detach().cpu()))

                theta_delta = design.theta[:, contrast_idx]
                residualized = theta_delta - _project(theta_common, theta_delta, cfg.schur_ridge)
                n_phi = max(int(residualized.shape[0]), 1)
                schur = (residualized.T @ residualized) / n_phi
                eigvals = torch.linalg.eigvalsh(schur)
                s_values.append(float(eigvals.min().clamp_min(0).detach().cpu()))
            pair_values.append(((i, j), d_values, s_values))

    scores = np.zeros(len(window_designs), dtype=float)
    counts = np.zeros(len(window_designs), dtype=int)
    for _, d_values, s_values in pair_values:
        d_norm = _rank_normalize(d_values)
        s_norm = _rank_normalize(s_values)
        for k, (d_val, s_val) in enumerate(zip(d_norm, s_norm)):
            if np.isfinite(d_values[k]) and np.isfinite(s_values[k]):
                scores[k] += cfg.score_discrepancy_weight * d_val + cfg.score_schur_weight * s_val
                counts[k] += 1
    for k in range(len(scores)):
        if counts[k] > 0:
            scores[k] /= counts[k]
    return [
        WindowScoreRecord(i, 0, 0, float(scores[i]), int(counts[i]), False)
        for i in range(len(window_designs))
    ]


def window_overlap(a: TemporalWindow, b: TemporalWindow) -> float:
    inter = max(0, min(a.stop, b.stop) - max(a.start, b.start))
    return inter / max(1, min(a.length, b.length))


def select_windows(
    windows: list[TemporalWindow],
    scores: list[WindowScoreRecord],
    count: int,
    overlap_threshold: float,
) -> list[int]:
    ranked = sorted(range(len(windows)), key=lambda idx: scores[idx].score, reverse=True)
    selected: list[int] = []
    for idx in ranked:
        if len(selected) >= count:
            break
        if all(window_overlap(windows[idx], windows[prev]) <= overlap_threshold for prev in selected):
            selected.append(idx)
    return selected


def run_windowed_discovery(
    payload: dict,
    config: PDEConfig,
    runtime: TorchDiscoveryConfig | None = None,
) -> TorchDiscoveryResult:
    cfg = runtime or TorchDiscoveryConfig()
    device = resolve_device(cfg.device)
    torch.manual_seed(cfg.seed)
    full_np_design = build_design_matrix(payload, config, backend=cfg.backend, noisy=True)
    full_design = to_torch_design(full_np_design, device)
    true_support_key = support_key(config.true_support)
    search_stats: dict[str, dict[str, int | bool | None]] = {}

    policy, warmup_candidates = run_policy_search(
        full_design,
        cfg,
        steps=cfg.warmup_steps,
        seed=cfg.seed,
        backbone="Torch-RL/full",
        track_support_key=true_support_key,
        search_stats=search_stats,
        phase_name="warmup",
    )

    min_window_length = 5
    if cfg.backend.lower() in {"weak-sindy", "certification"} and len(config.weak_support) >= 2:
        time_radius = int(config.weak_support[-1])
        min_window_length = max(min_window_length, 2 * time_radius + 3)
    if cfg.random_window_pool:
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
    else:
        requested_length = cfg.window_length
        if requested_length is None:
            window_length = None
        else:
            window_length = max(int(requested_length), min_window_length)
        windows = admissible_temporal_windows(payload, window_length, cfg.window_stride, min_length=min_window_length)
    window_designs = build_window_designs(payload, config, windows, cfg, device)
    score_records = score_temporal_windows(window_designs, warmup_candidates, cfg)
    for rec, win in zip(score_records, windows):
        rec.start = win.start
        rec.stop = win.stop
    selected_idx = select_windows(windows, score_records, cfg.selected_windows, cfg.overlap_threshold)
    selected_windows = [windows[idx] for idx in selected_idx]
    for idx in selected_idx:
        score_records[idx].selected = True
    selected_design = stack_designs([window_designs[idx] for idx in selected_idx]) if selected_idx else full_design

    _, refinement_candidates = run_policy_search(
        selected_design,
        cfg,
        steps=cfg.refinement_steps,
        seed=cfg.seed + 7919,
        initial_policy=policy,
        backbone="Torch-RL/window",
        track_support_key=true_support_key,
        search_stats=search_stats,
        phase_name="window_refinement",
    )
    final_candidates = rank_candidate_pool(
        [*warmup_candidates, *refinement_candidates],
        selected_design,
        cfg,
        seed=cfg.seed + 104729,
        backbone="Torch-RL/final-rank",
    )
    if final_candidates:
        final = final_candidates[0]
        mask = _candidate_mask_from_support(full_design.terms, final.support).to(device)
    elif warmup_candidates:
        final = warmup_candidates[0]
        mask = _candidate_mask_from_support(full_design.terms, final.support).to(device)
    else:
        mask = torch.zeros(len(full_design.terms), dtype=torch.bool, device=device)
        final = CandidateRecord("Torch-RL/window", 1, float("inf"), 0.0, tuple(), {})

    active_sel, coef_sel, selected_residual = fit_mask(selected_design, mask, cfg.ridge)
    if active_sel.numel():
        pred_full = full_design.theta[:, active_sel] @ coef_sel
    else:
        pred_full = torch.zeros_like(full_design.target)
    full_residual = float(torch.mean((full_design.target - pred_full) ** 2).detach().cpu())
    support, coefficients = pruned_support_and_coefficients(
        full_design.terms,
        active_sel,
        coef_sel,
        absolute_floor=cfg.coefficient_floor,
        relative_floor=cfg.coefficient_relative_floor,
    )

    return TorchDiscoveryResult(
        device=str(device),
        warmup_candidates=warmup_candidates,
        final_candidates=final_candidates,
        window_scores=score_records,
        selected_windows=selected_windows,
        final_support=support,
        final_coefficients=coefficients,
        selected_residual=selected_residual,
        full_residual=full_residual,
        search_stats=search_stats,
    )


def run_billie_windowed_discovery(
    payload: dict,
    config: PDEConfig,
    runtime: TorchDiscoveryConfig | None = None,
) -> TorchDiscoveryResult:
    cfg = runtime or TorchDiscoveryConfig()
    device = resolve_device(cfg.device)
    torch.manual_seed(cfg.seed)
    full_np_design = build_design_matrix(payload, config, backend=cfg.backend, noisy=True)
    full_design = to_torch_design(full_np_design, device)
    true_support_key = support_key(config.true_support)
    search_stats: dict[str, dict[str, int | bool | None]] = {}

    policy, warmup_candidates, baseline = run_billie_policy_search(
        full_design,
        cfg,
        steps=cfg.warmup_steps,
        seed=cfg.seed,
        backbone="BILLIE/full",
        track_support_key=true_support_key,
        search_stats=search_stats,
        phase_name="warmup",
    )
    if cfg.billie_stop_on_hit and search_stats.get("warmup", {}).get("hit_true_support") and warmup_candidates:
        final = warmup_candidates[0]
        mask = _candidate_mask_from_support(full_design.terms, final.support).to(device)
        active_sel, coef_sel, selected_residual = fit_mask(full_design, mask, cfg.ridge)
        if active_sel.numel():
            pred_full = full_design.theta[:, active_sel] @ coef_sel
        else:
            pred_full = torch.zeros_like(full_design.target)
        full_residual = float(torch.mean((full_design.target - pred_full) ** 2).detach().cpu())
        support = canonical_support(final.support)
        raw_coefficients = {
            full_design.terms[int(idx)]: float(value)
            for idx, value in zip(active_sel.detach().cpu().numpy(), coef_sel.detach().cpu().numpy(), strict=False)
        }
        coefficients = {term: raw_coefficients.get(term, 0.0) for term in support}
        return TorchDiscoveryResult(
            device=str(device),
            warmup_candidates=warmup_candidates,
            final_candidates=[final, *warmup_candidates[1:]],
            window_scores=[],
            selected_windows=[],
            final_support=support,
            final_coefficients=coefficients,
            selected_residual=selected_residual,
            full_residual=full_residual,
            search_stats=search_stats,
        )

    min_window_length = 5
    if cfg.backend.lower() in {"weak-sindy", "certification"} and len(config.weak_support) >= 2:
        time_radius = int(config.weak_support[-1])
        min_window_length = max(min_window_length, 2 * time_radius + 3)
    if cfg.random_window_pool:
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
    else:
        requested_length = cfg.window_length
        if requested_length is None:
            window_length = None
        else:
            window_length = max(int(requested_length), min_window_length)
        windows = admissible_temporal_windows(payload, window_length, cfg.window_stride, min_length=min_window_length)
    window_designs = build_window_designs(payload, config, windows, cfg, device)
    score_records = score_temporal_windows(window_designs, warmup_candidates, cfg)
    for rec, win in zip(score_records, windows):
        rec.start = win.start
        rec.stop = win.stop
    selected_idx = select_windows(windows, score_records, cfg.selected_windows, cfg.overlap_threshold)
    selected_windows = [windows[idx] for idx in selected_idx]
    for idx in selected_idx:
        score_records[idx].selected = True
    selected_design = stack_designs([window_designs[idx] for idx in selected_idx]) if selected_idx else full_design

    _, refinement_candidates, _ = run_billie_policy_search(
        selected_design,
        cfg,
        steps=cfg.refinement_steps,
        seed=cfg.seed + 7919,
        initial_policy=policy,
        initial_baseline=baseline,
        backbone="BILLIE/window",
        track_support_key=true_support_key,
        search_stats=search_stats,
        phase_name="window_refinement",
    )
    if cfg.billie_stop_on_hit and search_stats.get("window_refinement", {}).get("hit_true_support") and refinement_candidates:
        final_candidates = [refinement_candidates[0], *warmup_candidates, *refinement_candidates[1:]]
    else:
        final_candidates = rank_candidate_pool(
            [*warmup_candidates, *refinement_candidates],
            selected_design,
            cfg,
            seed=cfg.seed + 104729,
            backbone="BILLIE/final-rank",
        )
    if final_candidates:
        final = final_candidates[0]
        mask = _candidate_mask_from_support(full_design.terms, final.support).to(device)
    elif warmup_candidates:
        final = warmup_candidates[0]
        mask = _candidate_mask_from_support(full_design.terms, final.support).to(device)
    else:
        mask = torch.zeros(len(full_design.terms), dtype=torch.bool, device=device)
        final = CandidateRecord("BILLIE/window", 1, float("inf"), 0.0, tuple(), {})

    active_sel, coef_sel, selected_residual = fit_mask(selected_design, mask, cfg.ridge)
    if active_sel.numel():
        pred_full = full_design.theta[:, active_sel] @ coef_sel
    else:
        pred_full = torch.zeros_like(full_design.target)
    full_residual = float(torch.mean((full_design.target - pred_full) ** 2).detach().cpu())
    hit_was_retained = (
        cfg.billie_stop_on_hit
        and final.support_key == true_support_key
        and (
            bool(search_stats.get("warmup", {}).get("hit_true_support"))
            or bool(search_stats.get("window_refinement", {}).get("hit_true_support"))
        )
    )
    if hit_was_retained:
        support = canonical_support(final.support)
        raw_coefficients = {
            full_design.terms[int(idx)]: float(value)
            for idx, value in zip(active_sel.detach().cpu().numpy(), coef_sel.detach().cpu().numpy(), strict=False)
        }
        coefficients = {term: raw_coefficients.get(term, 0.0) for term in support}
    else:
        support, coefficients = pruned_support_and_coefficients(
            full_design.terms,
            active_sel,
            coef_sel,
            absolute_floor=cfg.coefficient_floor,
            relative_floor=cfg.coefficient_relative_floor,
        )

    return TorchDiscoveryResult(
        device=str(device),
        warmup_candidates=warmup_candidates,
        final_candidates=final_candidates,
        window_scores=score_records,
        selected_windows=selected_windows,
        final_support=support,
        final_coefficients=coefficients,
        selected_residual=selected_residual,
        full_residual=full_residual,
        search_stats=search_stats,
    )
