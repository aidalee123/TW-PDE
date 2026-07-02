from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import PDE_LIST, get_config
from .library import get_observed_array, load_field


BACKBONE_MARKERS = {"Weak-SINDy": "s", "PDE-FIND": "o", "DeePyMoD": "^"}


def _color(row) -> str:
    if bool(row.get("residual_pass", False)):
        return "#98df8a"
    if bool(row.get("true_support_flag", False)):
        return "#d62728"
    return "black"


def plot_main_pde(root: Path, pde: str) -> Path:
    config = get_config(pde)
    data_dir = root / "data" / pde
    fig_dir = root / "figures" / pde
    fig_dir.mkdir(parents=True, exist_ok=True)
    initial = pd.read_csv(data_dir / "candidate_status_initial.csv")
    counts = pd.read_csv(data_dir / "candidate_counts_by_round.csv")
    payload = load_field(data_dir / f"{pde}_default.npz")
    clean = get_observed_array(payload, config, noisy=False)
    noisy = get_observed_array(payload, config, noisy=True)
    x = np.asarray(payload["x"], dtype=float)
    t = np.asarray(payload["t"], dtype=float)

    fig = plt.figure(figsize=(14.5, 4.7), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 0.9, 1.65])
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    ax2 = fig.add_subplot(gs[0, 2])

    ymap = {"Weak-SINDy": 2, "PDE-FIND": 1, "DeePyMoD": 0}
    for backbone, marker in BACKBONE_MARKERS.items():
        sub = initial[initial["backbone"] == backbone].sort_values("native_rank").head(10)
        for _, row in sub.iterrows():
            edge = "#f2c200" if bool(row.get("local_certification_flag", False)) and bool(row.get("residual_pass", False)) else "white"
            ax0.scatter(
                row["native_rank"],
                ymap[backbone],
                marker=marker,
                s=74,
                color=_color(row),
                edgecolor=edge,
                linewidth=1.8,
                zorder=3,
            )
    ax0.set_yticks([0, 1, 2], ["DeePyMoD", "PDE-FIND", "Weak-SINDy"])
    ax0.set_xticks(range(1, 11))
    ax0.set_xlabel("Native rank on $D_0$")
    ax0.set_title("(a) initial candidate status", loc="left", fontsize=10)
    ax0.grid(True, axis="x", color="0.88", lw=0.6)
    ax0.set_xlim(0.5, 10.5)

    ax1.plot(counts["round"], counts["n_res"], color="#2ca02c", marker="o", label="$N_n^{res}$")
    ax1.plot(counts["round"], counts["n_out"], color="#d8a600", marker="s", label="$N_n^{out}$")
    ax1.set_xlabel("Acquisition round")
    ax1.set_ylabel("Candidate count")
    ax1.set_title("(b) retained supports", loc="left", fontsize=10)
    ax1.grid(True, color="0.90", lw=0.6)
    ax1.legend(frameon=False, fontsize=8)

    if config.name == "lambda_omega":
        idxs = [0, clean.shape[0] // 2, clean.shape[0] - 1]
        vmax = np.percentile(np.abs(clean[:, 0]), 99)
        for j, idx in enumerate(idxs):
            inset = ax2.inset_axes([j / 3 + 0.01, 0.15, 0.30, 0.68])
            inset.imshow(clean[idx, 0], cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower")
            inset.set_title(f"t={t[idx]:.2g}", fontsize=8)
            inset.set_xticks([])
            inset.set_yticks([])
        ax2.set_axis_off()
    else:
        idxs = [0, clean.shape[0] // 2, clean.shape[0] - 1]
        colors = ["#1f77b4", "#ff7f0e", "#111111"]
        for color, idx in zip(colors, idxs):
            ax2.plot(x, clean[idx], color=color, lw=1.6, label=f"clean t={t[idx]:.3g}")
        ax2.plot(x, noisy[-1], color="0.55", lw=0.9, alpha=0.7, label="noisy final")
        ax2.set_xlabel("x")
        ax2.set_ylabel("u")
        ax2.legend(frameon=False, fontsize=8, ncol=2)
    rep = counts.iloc[-1]["representative_support"]
    ax2.set_title(f"(c) clean snapshots and final representative\n{rep}", loc="left", fontsize=10)

    fig.suptitle(config.display_name, fontsize=12)
    out = fig_dir / f"fig_main_{pde}.pdf"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_ablation_incremental_vs_random(root: Path) -> Path:
    df = pd.read_csv(root / "data" / "ablation_incremental_vs_random.csv")
    fig, axes = plt.subplots(2, 6, figsize=(17.5, 5.6), sharex=True, constrained_layout=True)
    for col, pde in enumerate(PDE_LIST):
        config = get_config(pde)
        for row, metric in enumerate(["n_res", "n_out"]):
            ax = axes[row, col]
            prop = df[(df.pde == pde) & (df.policy == "proposed")]
            rnd = df[(df.pde == pde) & (df.policy == "random")]
            rnd_stats = rnd.groupby("round")[metric].agg(["mean", "std"]).reset_index()
            ax.plot(prop["round"], prop[metric], color="#2ca02c" if metric == "n_res" else "#d8a600", lw=2.0, label="proposed")
            ax.plot(rnd_stats["round"], rnd_stats["mean"], color="0.25", lw=1.5, label="random mean")
            ax.fill_between(
                rnd_stats["round"],
                np.maximum(0, rnd_stats["mean"] - rnd_stats["std"].fillna(0)),
                rnd_stats["mean"] + rnd_stats["std"].fillna(0),
                color="0.75",
                alpha=0.5,
                linewidth=0,
            )
            ax.set_title(config.display_name if row == 0 else "", fontsize=9)
            ax.grid(True, color="0.90", lw=0.6)
            if col == 0:
                ax.set_ylabel("$N^{res}$" if metric == "n_res" else "$N^{out}$")
            if row == 1:
                ax.set_xlabel("round")
            if row == 0 and col == 5:
                ax.legend(frameon=False, fontsize=8)
    out = root / "figures" / "fig_ablation_incremental_vs_random.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_ablation_collinearity(root: Path) -> Path:
    df = pd.read_csv(root / "data" / "ablation_collinearity_audit.csv")
    fig, axes = plt.subplots(2, 6, figsize=(17.5, 5.6), sharex=True, constrained_layout=True)
    for col, pde in enumerate(PDE_LIST):
        config = get_config(pde)
        sub = df[df.pde == pde]
        axes[0, col].plot(sub["round"], sub["r_col"], color="#9467bd", marker="o")
        axes[1, col].plot(sub["round"], sub["true_retained_after_collinearity"], color="#d8a600", marker="s")
        axes[0, col].set_title(config.display_name, fontsize=9)
        for row in range(2):
            axes[row, col].grid(True, color="0.90", lw=0.6)
            if row == 1:
                axes[row, col].set_xlabel("round")
        if col == 0:
            axes[0, col].set_ylabel("$R^{col}_n$")
            axes[1, col].set_ylabel("$T^{keep}_n$")
        axes[0, col].set_ylim(-0.05, max(1.0, float(sub["r_col"].max()) + 0.5))
        axes[1, col].set_ylim(-0.05, 1.05)
    out = root / "figures" / "fig_ablation_collinearity_audit.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out
