from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import PDEConfig


@dataclass(frozen=True)
class DenoiserConfig:
    kind: str = "coordinate"
    steps: int = 250
    hidden: int = 24
    lr: float = 1e-3
    max_freq: int = 6
    batch_size: int = 65536
    mask_rate: float = 0.12
    smooth_weight: float = 1e-3
    data_weight: float = 0.08
    freq_weight: float = 2e-4
    seed: int = 2026
    device: str = "cpu"
    verbose: bool = False


class ResidualDenoiser2D(nn.Module):
    def __init__(self, channels: int, hidden: int) -> None:
        super().__init__()
        self.inp = nn.Conv2d(channels, hidden, 3, padding=1)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(hidden, hidden, 3, padding=d, dilation=d),
                    nn.SiLU(),
                    nn.Conv2d(hidden, hidden, 3, padding=1),
                )
                for d in (1, 2, 4, 1)
            ]
        )
        self.out = nn.Conv2d(hidden, 1, 3, padding=1)

    def forward(self, x: torch.Tensor, noisy: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.inp(x))
        for block in self.blocks:
            h = F.silu(h + block(h))
        return noisy + 0.25 * torch.tanh(self.out(h))


class ResidualDenoiser3D(nn.Module):
    def __init__(self, channels: int, hidden: int) -> None:
        super().__init__()
        self.inp = nn.Conv3d(channels, hidden, 3, padding=1)
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv3d(hidden, hidden, 3, padding=d, dilation=d),
                    nn.SiLU(),
                    nn.Conv3d(hidden, hidden, 3, padding=1),
                )
                for d in (1, 2, 1)
            ]
        )
        self.out = nn.Conv3d(hidden, 1, 3, padding=1)

    def forward(self, x: torch.Tensor, noisy: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.inp(x))
        for block in self.blocks:
            h = F.silu(h + block(h))
        return noisy + 0.25 * torch.tanh(self.out(h))


class CoordinateDenoiser(nn.Module):
    def __init__(self, in_features: int, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _normalise(field: np.ndarray) -> tuple[np.ndarray, float, float]:
    arr = np.asarray(field, dtype=np.float32)
    mean = float(np.mean(arr))
    std = float(np.std(arr) + 1e-12)
    return (arr - mean) / std, mean, std


def _fourier_features(coords: torch.Tensor, max_freq: int) -> torch.Tensor:
    feats = [coords]
    for freq in range(1, max(1, int(max_freq)) + 1):
        scaled = torch.pi * float(freq) * coords
        feats.extend([torch.sin(scaled), torch.cos(scaled)])
    return torch.cat(feats, dim=1)


def _coord_grid(shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
    axes = [torch.linspace(-1.0, 1.0, n, device=device) for n in shape]
    mesh = torch.meshgrid(*axes, indexing="ij")
    return torch.stack([m.flatten() for m in mesh], dim=1)


def _coordinate_smoothness(out: torch.Tensor) -> torch.Tensor:
    losses = []
    for dim in range(out.dim()):
        if out.shape[dim] > 1:
            diff = out.diff(dim=dim)
            losses.append(torch.mean(diff * diff))
    return torch.stack(losses).mean() if losses else torch.tensor(0.0, dtype=out.dtype, device=out.device)


def _train_coordinate_field(field: np.ndarray, cfg: DenoiserConfig) -> np.ndarray:
    normed, mean, std = _normalise(field)
    device = torch.device(cfg.device if cfg.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(cfg.seed)
    target = torch.as_tensor(normed.flatten()[:, None], dtype=torch.float32, device=device)
    coords = _coord_grid(normed.shape, device)
    features = _fourier_features(coords, cfg.max_freq)
    model = CoordinateDenoiser(features.shape[1], cfg.hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-6)
    n = target.shape[0]
    batch_size = min(max(1024, int(cfg.batch_size)), n)
    smooth_every = 5 if n > 120_000 else 1
    for step in range(max(1, cfg.steps)):
        if batch_size < n:
            idx = torch.randint(0, n, (batch_size,), device=device)
            pred = model(features[idx])
            loss = torch.mean((pred - target[idx]) ** 2)
        else:
            pred = model(features)
            loss = torch.mean((pred - target) ** 2)
        if cfg.smooth_weight > 0 and (step % smooth_every == 0):
            if n <= 120_000:
                full = model(features).view(*normed.shape)
            else:
                probe = torch.randint(0, n, (min(120_000, n),), device=device)
                full = model(features[probe]).flatten()
            if full.dim() == len(normed.shape):
                loss = loss + cfg.smooth_weight * _coordinate_smoothness(full)
            else:
                loss = loss + cfg.smooth_weight * torch.mean(full * full) * 1e-3
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if cfg.verbose and (step + 1) % 100 == 0:
            print(f"coordinate denoiser step {step + 1}/{cfg.steps} loss={float(loss.detach().cpu()):.3e}", flush=True)
    chunks = []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            chunks.append(model(features[start : start + batch_size]).detach().cpu())
    out = torch.cat(chunks, dim=0).numpy().reshape(normed.shape)
    return (out * std + mean).astype(np.float32)


def _coord_channels_2d(shape: tuple[int, int], device: torch.device) -> torch.Tensor:
    nt, nx = shape
    tt = torch.linspace(-1.0, 1.0, nt, device=device).view(1, 1, nt, 1).expand(1, 1, nt, nx)
    xx = torch.linspace(-1.0, 1.0, nx, device=device).view(1, 1, 1, nx).expand(1, 1, nt, nx)
    return torch.cat([tt, xx], dim=1)


def _coord_channels_3d(shape: tuple[int, int, int], device: torch.device) -> torch.Tensor:
    nt, nx, ny = shape
    tt = torch.linspace(-1.0, 1.0, nt, device=device).view(1, 1, nt, 1, 1).expand(1, 1, nt, nx, ny)
    xx = torch.linspace(-1.0, 1.0, nx, device=device).view(1, 1, 1, nx, 1).expand(1, 1, nt, nx, ny)
    yy = torch.linspace(-1.0, 1.0, ny, device=device).view(1, 1, 1, 1, ny).expand(1, 1, nt, nx, ny)
    return torch.cat([tt, xx, yy], dim=1)


def _masked_input(noisy: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    dims = noisy.dim()
    if dims == 4:
        avg = F.avg_pool2d(noisy, 3, stride=1, padding=1)
    elif dims == 5:
        avg = F.avg_pool3d(noisy, 3, stride=1, padding=1)
    else:
        raise ValueError(f"Unsupported tensor rank {dims}.")
    return torch.where(mask, avg, noisy)


def _smoothness_loss(out: torch.Tensor) -> torch.Tensor:
    losses = []
    for dim in range(2, out.dim()):
        diff = out.diff(dim=dim)
        losses.append(torch.mean(diff * diff))
    return torch.stack(losses).mean()


def _high_frequency_loss(out: torch.Tensor) -> torch.Tensor:
    if out.dim() == 4:
        spec = torch.fft.rfft2(out[:, :, 1:-1, 1:-1], norm="ortho")
        nt, nxh = spec.shape[-2], spec.shape[-1]
        kt = torch.fft.fftfreq(nt, device=out.device).abs().view(nt, 1)
        kx = torch.fft.rfftfreq((nxh - 1) * 2, device=out.device).abs().view(1, nxh)
        radius = torch.sqrt(kt * kt + kx * kx)
    else:
        spec = torch.fft.rfftn(out[:, :, 1:-1, 1:-1, 1:-1], dim=(-3, -2, -1), norm="ortho")
        nt, nx, nyh = spec.shape[-3], spec.shape[-2], spec.shape[-1]
        kt = torch.fft.fftfreq(nt, device=out.device).abs().view(nt, 1, 1)
        kx = torch.fft.fftfreq(nx, device=out.device).abs().view(1, nx, 1)
        ky = torch.fft.rfftfreq((nyh - 1) * 2, device=out.device).abs().view(1, 1, nyh)
        radius = torch.sqrt(kt * kt + kx * kx + ky * ky)
    gate = (radius > torch.quantile(radius.flatten(), 0.65)).to(spec.real.dtype)
    return torch.mean((spec.real * spec.real + spec.imag * spec.imag) * gate)


def _train_single_field(field: np.ndarray, cfg: DenoiserConfig) -> np.ndarray:
    if cfg.kind.lower() in {"coordinate", "coord", "neural_field"}:
        return _train_coordinate_field(field, cfg)
    if cfg.kind.lower() not in {"conv", "convolutional", "noise2self"}:
        raise ValueError(f"Unknown denoiser kind {cfg.kind!r}.")
    normed, mean, std = _normalise(field)
    device = torch.device(cfg.device if cfg.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(cfg.seed)
    if normed.ndim == 2:
        noisy = torch.as_tensor(normed[None, None], dtype=torch.float32, device=device)
        coords = _coord_channels_2d(normed.shape, device)
        model: nn.Module = ResidualDenoiser2D(channels=4, hidden=cfg.hidden).to(device)
    elif normed.ndim == 3:
        noisy = torch.as_tensor(normed[None, None], dtype=torch.float32, device=device)
        coords = _coord_channels_3d(normed.shape, device)
        model = ResidualDenoiser3D(channels=5, hidden=max(8, cfg.hidden // 2)).to(device)
    else:
        raise ValueError(f"Unsupported field shape {field.shape}.")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-5)
    for step in range(max(1, cfg.steps)):
        mask = torch.rand_like(noisy) < cfg.mask_rate
        masked = _masked_input(noisy, mask)
        inp = torch.cat([masked, coords, mask.to(noisy.dtype)], dim=1)
        out = model(inp, masked)
        loss_mask = torch.mean((out[mask] - noisy[mask]) ** 2) if bool(mask.any()) else torch.mean((out - noisy) ** 2)
        loss = loss_mask
        loss = loss + cfg.smooth_weight * _smoothness_loss(out)
        loss = loss + cfg.data_weight * torch.mean((out - noisy) ** 2)
        if cfg.freq_weight > 0:
            loss = loss + cfg.freq_weight * _high_frequency_loss(out)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if cfg.verbose and (step + 1) % 100 == 0:
            print(f"denoiser step {step + 1}/{cfg.steps} loss={float(loss.detach().cpu()):.3e}", flush=True)

    with torch.no_grad():
        zeros = torch.zeros_like(noisy)
        inp = torch.cat([noisy, coords, zeros], dim=1)
        out = model(inp, noisy).detach().cpu().numpy()[0, 0]
    return (out * std + mean).astype(np.float32)


def denoise_payload(payload: dict, config: PDEConfig, denoiser_cfg: DenoiserConfig) -> dict:
    sigma = float(payload.get("noise_sigma", 0.0) or 0.0)
    if sigma <= 0 or denoiser_cfg.steps <= 0:
        return dict(payload)
    out = dict(payload)
    if config.name in {"lambda_omega", "nonlinear_schrodinger", "gray_scott"} and "uv_noisy" in payload:
        arr = np.asarray(payload["uv_noisy"], dtype=np.float32)
        den = arr.copy()
        for comp in range(arr.shape[1]):
            den[:, comp] = _train_single_field(arr[:, comp], DenoiserConfig(**{**denoiser_cfg.__dict__, "seed": denoiser_cfg.seed + comp}))
        out["uv_noisy_raw"] = arr
        out["uv_noisy"] = den.astype(np.float32)
    elif config.name == "navier_stokes_vorticity" and "omega_noisy" in payload:
        arr = np.asarray(payload["omega_noisy"], dtype=np.float32)
        den = _train_single_field(arr, denoiser_cfg)
        den -= np.mean(den, axis=(1, 2), keepdims=True)
        out["omega_noisy_raw"] = arr
        out["omega_noisy"] = den.astype(np.float32)
    elif "u_noisy" in payload:
        arr = np.asarray(payload["u_noisy"], dtype=np.float32)
        out["u_noisy_raw"] = arr
        out["u_noisy"] = _train_single_field(arr, denoiser_cfg)
    out["denoised"] = np.array(True)
    out["denoiser_kind"] = np.array(denoiser_cfg.kind)
    out["denoiser_steps"] = np.array(int(denoiser_cfg.steps))
    out["denoiser_max_freq"] = np.array(int(denoiser_cfg.max_freq))
    return out
