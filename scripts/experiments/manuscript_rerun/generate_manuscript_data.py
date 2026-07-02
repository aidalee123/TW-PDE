from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np

from manuscript_common import DATA_ROOT, MANUSCRIPT_PDES, NOISE_LEVELS, PROJECT_ROOT, noise_tag, scenario_data_dir


sys.path.insert(0, str(PROJECT_ROOT / "src"))

from pdebench.config import config_to_jsonable, get_config
from pdebench.library import get_observed_array
from pdebench.simulators import SIMULATORS, add_noise


_CLEAN_CACHE: dict[str, dict] = {}


def save_payload(path: Path, config_name: str, payload: dict) -> None:
    config = get_config(config_name)
    out = dict(payload)
    out["metadata_json"] = np.array(json.dumps(config_to_jsonable(config)))
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)


def robust_limits(arr: np.ndarray) -> tuple[float, float]:
    values = np.asarray(arr, dtype=float)
    lo, hi = np.nanpercentile(values, [1, 99])
    if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
        lo, hi = float(np.nanmin(values)), float(np.nanmax(values))
    if lo == hi:
        lo -= 1.0
        hi += 1.0
    return float(lo), float(hi)


def plot_1d_preview(out: Path, payload: dict, pde: str) -> None:
    config = get_config(pde)
    clean = get_observed_array(payload, config, noisy=False)
    noisy = get_observed_array(payload, config, noisy=True)
    x = np.asarray(payload["x"], dtype=float)
    t = np.asarray(payload["t"], dtype=float)
    extent = [float(x[0]), float(x[-1]), float(t[0]), float(t[-1])]
    vmin, vmax = robust_limits(np.concatenate([clean.reshape(-1), noisy.reshape(-1)]))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), constrained_layout=True)
    for ax, arr, title in [(axes[0], clean, "clean"), (axes[1], noisy, "loaded field")]:
        im = ax.imshow(arr, aspect="auto", origin="lower", extent=extent, cmap="RdBu_r", vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("t")
        fig.colorbar(im, ax=ax, shrink=0.82)
    fig.suptitle(config.display_name)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def plot_2d_snapshot(out: Path, payload: dict, pde: str) -> None:
    config = get_config(pde)
    field = get_observed_array(payload, config, noisy=True)
    t = np.asarray(payload["t"], dtype=float)
    idxs = [0, len(t) // 2, len(t) - 1]
    if pde == "gray_scott":
        fig, axes = plt.subplots(2, 3, figsize=(9.0, 5.8), constrained_layout=True)
        for col, idx in enumerate(idxs):
            for row, comp in enumerate([0, 1]):
                arr = field[idx, comp]
                vmin, vmax = robust_limits(field[:, comp])
                axes[row, col].imshow(arr, origin="lower", cmap="viridis", vmin=vmin, vmax=vmax)
                axes[row, col].set_title(f"{'u' if comp == 0 else 'v'}, t={t[idx]:.3g}")
                axes[row, col].set_xticks([])
                axes[row, col].set_yticks([])
    else:
        fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.1), constrained_layout=True)
        vmin, vmax = robust_limits(field)
        for ax, idx in zip(axes, idxs, strict=False):
            ax.imshow(field[idx], origin="lower", cmap="RdBu_r", vmin=vmin, vmax=vmax)
            ax.set_title(f"t={t[idx]:.3g}")
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(config.display_name)
    fig.savefig(out, dpi=180)
    plt.close(fig)


def animate_2d(out: Path, payload: dict, pde: str, fps: int = 8) -> None:
    config = get_config(pde)
    field = get_observed_array(payload, config, noisy=True)
    t = np.asarray(payload["t"], dtype=float)
    stride = max(1, len(t) // 80)
    frames = list(range(0, len(t), stride))
    if frames[-1] != len(t) - 1:
        frames.append(len(t) - 1)

    if pde == "gray_scott":
        fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.4), constrained_layout=True)
        limits = [robust_limits(field[:, comp]) for comp in [0, 1]]
        images = []
        for ax, comp, label in zip(axes, [0, 1], ["u", "v"], strict=False):
            vmin, vmax = limits[comp]
            images.append(ax.imshow(field[0, comp], origin="lower", cmap="viridis", vmin=vmin, vmax=vmax))
            ax.set_title(label)
            ax.set_xticks([])
            ax.set_yticks([])
    else:
        fig, ax = plt.subplots(1, 1, figsize=(4.2, 3.8), constrained_layout=True)
        vmin, vmax = robust_limits(field)
        images = [ax.imshow(field[0], origin="lower", cmap="RdBu_r", vmin=vmin, vmax=vmax)]
        ax.set_xticks([])
        ax.set_yticks([])

    title = fig.suptitle(f"{config.display_name}, t={t[0]:.3g}")

    def update(frame_idx: int):
        idx = frames[frame_idx]
        if pde == "gray_scott":
            images[0].set_data(field[idx, 0])
            images[1].set_data(field[idx, 1])
        else:
            images[0].set_data(field[idx])
        title.set_text(f"{config.display_name}, t={t[idx]:.3g}")
        return [*images, title]

    ani = animation.FuncAnimation(fig, update, frames=len(frames), interval=1000 / fps, blit=False)
    try:
        ani.save(out, writer=animation.PillowWriter(fps=fps))
    finally:
        plt.close(fig)


def generate_one(pde: str, noise: float, data_root: Path, overwrite: bool) -> Path:
    out_dir = scenario_data_dir(pde, noise, data_root)
    data_path = out_dir / "simulated_data.npz"
    manifest_path = out_dir / "data_manifest.json"
    if data_path.exists() and not overwrite:
        return data_path
    config = get_config(pde)
    if pde not in _CLEAN_CACHE:
        _CLEAN_CACHE[pde] = SIMULATORS[pde]()
    clean_payload = _CLEAN_CACHE[pde]
    noise_seed = 2026 + int(round(float(noise) * 1000))
    payload = add_noise(clean_payload, config, sigma=float(noise), seed=noise_seed)
    save_payload(data_path, pde, payload)
    if pde in {"navier_stokes_vorticity", "gray_scott"}:
        plot_2d_snapshot(out_dir / "field_preview.png", payload, pde)
        animate_2d(out_dir / "field_preview.gif", payload, pde)
    else:
        plot_1d_preview(out_dir / "field_preview.png", payload, pde)
    manifest = {
        "pde": pde,
        "noise": float(noise),
        "noise_seed": noise_seed,
        "data_path": str(data_path),
        "preview_png": str(out_dir / "field_preview.png"),
        "preview_gif": str(out_dir / "field_preview.gif") if pde in {"navier_stokes_vorticity", "gray_scott"} else "",
        "config": config_to_jsonable(config),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return data_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate manuscript rerun datasets and previews.")
    parser.add_argument("--pdes", nargs="*", default=MANUSCRIPT_PDES)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    for pde in args.pdes:
        for noise in NOISE_LEVELS[pde]:
            path = generate_one(pde, float(noise), args.data_root, args.overwrite)
            print(f"generated {pde} {noise_tag(noise)} -> {path}", flush=True)


if __name__ == "__main__":
    main()
