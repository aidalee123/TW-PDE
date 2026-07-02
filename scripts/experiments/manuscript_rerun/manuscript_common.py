from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Iterable


os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCRIPT_DIR = Path(__file__).resolve().parent
EXPERIMENT_SCRIPT = PROJECT_ROOT / "scripts" / "experiments" / "run_final_new_logic_experiments.py"
DEFAULT_PYTHON = Path(sys.executable)
DATA_ROOT = PROJECT_ROOT / "data" / "manuscript_rerun"
RESULT_ROOT = PROJECT_ROOT / "results" / "0630_manuscript_rerun"

MANUSCRIPT_PDES = [
    "kuramoto_sivashinsky",
    "kdv",
    "biological_transport",
    "navier_stokes_vorticity",
    "gray_scott",
]

NOISE_LEVELS: dict[str, list[float]] = {
    "kuramoto_sivashinsky": [0.0, 0.25, 0.50],
    "kdv": [0.0, 0.25, 0.50],
    "biological_transport": [0.0, 0.25, 0.50],
    "navier_stokes_vorticity": [0.0, 0.10, 0.25],
    "gray_scott": [0.0, 0.10, 0.25],
}


@dataclass(frozen=True)
class DenoiseSpec:
    enabled: bool = False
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
    device: str = "cpu"


@dataclass(frozen=True)
class AttemptSpec:
    name: str
    batch_size: int = 60
    hidden_size: int = 32
    max_steps: int = 5
    max_step_ensemble: tuple[int, ...] = ()
    learning_rate: float = 1e-4
    entropy_weight: float = 5e-2
    repeat_bias: float = 2.5
    coefficient_floor: float = 1e-3
    report_coefficient_floor: float | None = None
    descriptor_activity_floor: float = 5e-2
    weak_support: tuple[int, ...] | None = None
    weak_stride: tuple[int, ...] | None = None
    weak_test_power: int | None = None
    ridge: float = 1e-6
    schur_ridge: float = 1e-8
    pool_quality_beta: float = 1.0
    min_updates: int = 300
    final_selection: str = "current_pool_loss"
    denoise: DenoiseSpec = DenoiseSpec()
    extra_flags: tuple[str, ...] = ()


MANUSCRIPT_DEFAULT = AttemptSpec(name="multi_horizon_235", max_step_ensemble=(2, 3, 5))

NOISY_DENOISERS: dict[str, DenoiseSpec] = {
    "kuramoto_sivashinsky": DenoiseSpec(enabled=True, steps=600, hidden=64, lr=2e-3, max_freq=6, smooth_weight=2e-3),
    "kdv": DenoiseSpec(enabled=True, steps=600, hidden=64, lr=2e-3, max_freq=7, smooth_weight=6e-3),
    "biological_transport": DenoiseSpec(enabled=True, steps=250, hidden=64, lr=2e-3, max_freq=6, smooth_weight=5e-3),
    "navier_stokes_vorticity": DenoiseSpec(enabled=True, kind="conv", steps=250, hidden=32, lr=1e-3, smooth_weight=1e-3, data_weight=0.08, freq_weight=2e-4),
    "gray_scott": DenoiseSpec(enabled=True, kind="conv", steps=250, hidden=32, lr=1e-3, smooth_weight=1e-3, data_weight=0.08, freq_weight=2e-4),
}

PDE_FALLBACKS: dict[str, list[AttemptSpec]] = {
    "kuramoto_sivashinsky": [
        replace(MANUSCRIPT_DEFAULT, name="archive_loss", final_selection="archive_loss"),
        replace(MANUSCRIPT_DEFAULT, name="denoise", denoise=NOISY_DENOISERS["kuramoto_sivashinsky"]),
    ],
    "kdv": [
        replace(MANUSCRIPT_DEFAULT, name="archive_loss", final_selection="archive_loss"),
        replace(MANUSCRIPT_DEFAULT, name="denoise", denoise=NOISY_DENOISERS["kdv"]),
    ],
    "biological_transport": [
        replace(MANUSCRIPT_DEFAULT, name="bio_batch80", batch_size=80, learning_rate=1.5e-4),
        replace(MANUSCRIPT_DEFAULT, name="bio_archive_loss", batch_size=80, learning_rate=1.5e-4, final_selection="archive_loss"),
        replace(MANUSCRIPT_DEFAULT, name="bio_denoise", batch_size=80, learning_rate=1.5e-4, denoise=NOISY_DENOISERS["biological_transport"]),
    ],
    "navier_stokes_vorticity": [
        replace(MANUSCRIPT_DEFAULT, name="ns_batch100", batch_size=100, repeat_bias=0.0, coefficient_floor=2e-3),
        replace(MANUSCRIPT_DEFAULT, name="ns_archive_loss", batch_size=100, repeat_bias=0.0, coefficient_floor=2e-3, final_selection="archive_loss"),
        replace(MANUSCRIPT_DEFAULT, name="ns_denoise", batch_size=100, repeat_bias=0.0, coefficient_floor=2e-3, denoise=NOISY_DENOISERS["navier_stokes_vorticity"]),
    ],
    "gray_scott": [
        replace(MANUSCRIPT_DEFAULT, name="gs_batch200", batch_size=200, repeat_bias=0.0, coefficient_floor=8e-3, learning_rate=9e-5),
        replace(MANUSCRIPT_DEFAULT, name="gs_archive_loss", batch_size=200, repeat_bias=0.0, coefficient_floor=8e-3, learning_rate=9e-5, final_selection="archive_loss"),
        replace(MANUSCRIPT_DEFAULT, name="gs_denoise", batch_size=200, repeat_bias=0.0, coefficient_floor=8e-3, learning_rate=9e-5, denoise=NOISY_DENOISERS["gray_scott"]),
    ],
}

PDE_NOISE_FALLBACKS: dict[tuple[str, float], list[AttemptSpec]] = {
    ("kdv", 0.10): [
        replace(
            MANUSCRIPT_DEFAULT,
            name="kdv_noise010_floor001",
            coefficient_floor=1e-2,
        ),
    ],
    ("kdv", 0.25): [
        replace(
            MANUSCRIPT_DEFAULT,
            name="kdv_noise025_floor001",
            coefficient_floor=1e-2,
        ),
    ],
    ("kdv", 0.50): [
        replace(
            MANUSCRIPT_DEFAULT,
            name="kdv_noise050_floor001",
            coefficient_floor=1e-2,
            learning_rate=8e-5,
        ),
    ],
    ("kuramoto_sivashinsky", 0.10): [
        replace(
            MANUSCRIPT_DEFAULT,
            name="ks_noise010_floor005",
            coefficient_floor=5e-2,
            final_selection="archive_loss",
        ),
    ],
    ("kuramoto_sivashinsky", 0.25): [
        replace(
            MANUSCRIPT_DEFAULT,
            name="ks_noise025_floor020",
            coefficient_floor=2e-1,
            final_selection="archive_loss",
        ),
    ],
    ("kuramoto_sivashinsky", 0.50): [
        replace(
            MANUSCRIPT_DEFAULT,
            name="ks_noise050_floor020",
            batch_size=30,
            learning_rate=8e-5,
            coefficient_floor=2e-1,
            final_selection="archive_loss",
        ),
    ],
    ("biological_transport", 0.0): [
        replace(
            MANUSCRIPT_DEFAULT,
            name="bio000_batch120_archive",
            batch_size=120,
            learning_rate=1.5e-4,
            final_selection="archive_loss",
        ),
    ],
    ("biological_transport", 0.25): [
        replace(
            MANUSCRIPT_DEFAULT,
            name="bio025_archive_report006",
            batch_size=80,
            learning_rate=1.5e-4,
            final_selection="archive_loss",
            report_coefficient_floor=6e-3,
        ),
    ],
    ("biological_transport", 0.50): [
        replace(
            MANUSCRIPT_DEFAULT,
            name="bio050_archive_report006",
            batch_size=80,
            learning_rate=1.2e-4,
            final_selection="archive_loss",
            report_coefficient_floor=6e-3,
        ),
    ],
    ("gray_scott", 0.10): [
        replace(
            MANUSCRIPT_DEFAULT,
            name="gs010_struct_report006",
            batch_size=120,
            learning_rate=8e-5,
            repeat_bias=0.0,
            coefficient_floor=1e-3,
            report_coefficient_floor=6e-3,
            final_selection="archive_loss",
            extra_flags=("--gray-scott-structure-prior", "0.02"),
        ),
    ],
    ("gray_scott", 0.25): [
        replace(
            MANUSCRIPT_DEFAULT,
            name="gs025_struct_report006",
            batch_size=520,
            learning_rate=9e-5,
            repeat_bias=0.0,
            coefficient_floor=3e-3,
            report_coefficient_floor=6e-3,
            final_selection="archive_loss",
            extra_flags=("--gray-scott-structure-prior", "0.02"),
        ),
    ],
}


def python_exe() -> Path:
    override = os.environ.get("PDE_RERUN_PYTHON")
    if override:
        return Path(override)
    return DEFAULT_PYTHON if DEFAULT_PYTHON.exists() else Path(sys.executable)


def noise_tag(noise: float) -> str:
    return f"noise_{int(round(float(noise) * 100)):03d}"


def scenario_data_dir(pde: str, noise: float, data_root: Path = DATA_ROOT) -> Path:
    return data_root / pde / noise_tag(noise)


def scenario_data_path(pde: str, noise: float, data_root: Path = DATA_ROOT) -> Path:
    return scenario_data_dir(pde, noise, data_root) / "simulated_data.npz"


def scenario_manifest_path(pde: str, noise: float, data_root: Path = DATA_ROOT) -> Path:
    return scenario_data_dir(pde, noise, data_root) / "data_manifest.json"


def preview_paths(pde: str, noise: float, data_root: Path = DATA_ROOT) -> list[Path]:
    base = scenario_data_dir(pde, noise, data_root)
    paths = [base / "field_preview.png"]
    if pde in {"navier_stokes_vorticity", "gray_scott"}:
        paths.append(base / "field_preview.gif")
    return paths


def all_scenarios(pdes: Iterable[str] | None = None) -> list[tuple[str, float]]:
    selected = list(pdes) if pdes else MANUSCRIPT_PDES
    return [(pde, noise) for pde in selected for noise in NOISE_LEVELS[pde]]


def attempts_for(pde: str, noise: float) -> list[AttemptSpec]:
    noise_attempts = PDE_NOISE_FALLBACKS.get((pde, round(float(noise), 2)), [])
    attempts = list(noise_attempts) if noise_attempts else [MANUSCRIPT_DEFAULT]
    if noise_attempts:
        attempts.append(MANUSCRIPT_DEFAULT)
    attempts.extend(PDE_FALLBACKS.get(pde, []))
    if float(noise) == 0.0:
        return [replace(item, denoise=DenoiseSpec(enabled=False)) for item in attempts if not item.name.endswith("denoise")]
    return attempts


def build_experiment_command(
    *,
    pde: str,
    noise: float,
    attempt: AttemptSpec,
    result_root: Path,
    data_root: Path,
    device: str,
    seed: int,
    print_every: int,
) -> list[str]:
    command = [
        str(python_exe()),
        str(EXPERIMENT_SCRIPT),
        "--root",
        str(result_root),
        "--mode",
        "main",
        "--pdes",
        pde,
        "--main-noise-levels",
        f"{float(noise):.6g}",
        "--data-root",
        str(data_root),
        "--main-iterations",
        "5000",
        "--topk-patience",
        "10",
        "--early-stop-rule",
        "top1_stability",
        "--early-patience",
        "10",
        "--min-updates",
        str(attempt.min_updates),
        "--final-selection",
        attempt.final_selection,
        "--no-tuned-main",
        "--device",
        device,
        "--seed",
        str(seed),
        "--top-k",
        "10",
        "--beam-width",
        "64",
        "--batch-size",
        str(attempt.batch_size),
        "--hidden-size",
        str(attempt.hidden_size),
        "--max-steps",
        str(attempt.max_steps),
        "--learning-rate",
        f"{attempt.learning_rate:.12g}",
        "--entropy-weight",
        f"{attempt.entropy_weight:.12g}",
        "--repeat-bias",
        f"{attempt.repeat_bias:.12g}",
        "--selected-windows",
        "1",
        "--window-pool-size",
        "64",
        "--window-min-ratio",
        "0.1",
        "--window-max-ratio",
        "0.5",
        "--ridge",
        f"{attempt.ridge:.12g}",
        "--coefficient-floor",
        f"{attempt.coefficient_floor:.12g}",
        "--descriptor-activity-floor",
        f"{attempt.descriptor_activity_floor:.12g}",
        "--schur-ridge",
        f"{attempt.schur_ridge:.12g}",
        "--score-discrepancy-weight",
        "0.5",
        "--score-schur-weight",
        "0.5",
        "--pool-quality-beta",
        f"{attempt.pool_quality_beta:.12g}",
        "--print-every",
        str(print_every),
        "--overwrite",
    ]
    if attempt.denoise.enabled:
        command.extend(
            [
                "--denoise",
                "--disable-denoise-overrides",
                "--denoise-kind",
                attempt.denoise.kind,
                "--denoise-steps",
                str(attempt.denoise.steps),
                "--denoise-hidden",
                str(attempt.denoise.hidden),
                "--denoise-lr",
                f"{attempt.denoise.lr:.12g}",
                "--denoise-max-freq",
                str(attempt.denoise.max_freq),
                "--denoise-batch-size",
                str(attempt.denoise.batch_size),
                "--denoise-mask-rate",
                f"{attempt.denoise.mask_rate:.12g}",
                "--denoise-smooth-weight",
                f"{attempt.denoise.smooth_weight:.12g}",
                "--denoise-data-weight",
                f"{attempt.denoise.data_weight:.12g}",
                "--denoise-freq-weight",
                f"{attempt.denoise.freq_weight:.12g}",
                "--denoise-device",
                attempt.denoise.device,
            ]
        )
    else:
        command.append("--no-denoise")
    if attempt.report_coefficient_floor is not None:
        command.extend(
            [
                "--report-coefficient-floor",
                f"{attempt.report_coefficient_floor:.12g}",
            ]
        )
    if attempt.weak_support is not None:
        command.extend(["--weak-support", *(str(v) for v in attempt.weak_support)])
    if attempt.weak_stride is not None:
        command.extend(["--weak-stride", *(str(v) for v in attempt.weak_stride)])
    if attempt.weak_test_power is not None:
        command.extend(["--weak-test-power", str(attempt.weak_test_power)])
    if attempt.max_step_ensemble:
        command.extend(["--max-step-ensemble", *(str(v) for v in attempt.max_step_ensemble)])
    command.extend(attempt.extra_flags)
    return command


def run_command(command: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("NUMEXPR_NUM_THREADS", "1")
    with log_path.open("w", encoding="utf-8") as log:
        log.write("$ " + " ".join(command) + "\n\n")
        log.flush()
        proc = subprocess.Popen(command, cwd=str(PROJECT_ROOT), stdout=log, stderr=subprocess.STDOUT, env=env, text=True)
        return proc.wait()


def read_single_metric(root: Path) -> dict | None:
    path = root / "final_metrics.csv"
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return rows[0] if rows else None


def copy_accepted_outputs(attempt_root: Path, accepted_root: Path) -> None:
    accepted_root.parent.mkdir(parents=True, exist_ok=True)
    if accepted_root.exists():
        shutil.rmtree(accepted_root)
    shutil.copytree(attempt_root, accepted_root)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def parse_case_args(default_pde: str | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one manuscript TW-PDE scenario or all noise levels for one PDE.")
    parser.add_argument("--pde", default=default_pde or "", choices=MANUSCRIPT_PDES)
    parser.add_argument("--noise", nargs="*", type=float, default=None)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--result-root", type=Path, default=RESULT_ROOT)
    parser.add_argument("--device", default=os.environ.get("TW_PDE_DEVICE", "cuda"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--print-every", type=int, default=100)
    parser.add_argument("--max-attempts", type=int, default=0, help="0 means use all configured attempts.")
    return parser.parse_args()


def scenario_seed(base_seed: int, pde: str, noise: float, attempt_name: str) -> int:
    text = f"{pde}|{float(noise):.4f}|{attempt_name}"
    value = int(base_seed)
    for char in text:
        value = (value * 131 + ord(char)) % 1_000_000_007
    return int(value % 1_000_000)


def aggregate_summaries(result_root: Path = RESULT_ROOT) -> None:
    summaries = []
    metrics = []
    for path in sorted((result_root / "scenario_summaries").glob("*__noise_*.json")):
        item = json.loads(path.read_text(encoding="utf-8"))
        summaries.append(item)
        metric = item.get("accepted_metric")
        if metric:
            metrics.append(metric)
    if summaries:
        keys = sorted({key for item in summaries for key in item.keys() if key != "attempts"})
        with (result_root / "scenario_summary.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=keys)
            writer.writeheader()
            for item in summaries:
                writer.writerow({key: item.get(key, "") for key in keys})
    if metrics:
        keys = sorted({key for item in metrics for key in item.keys()})
        with (result_root / "final_metrics_accepted.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=keys)
            writer.writeheader()
            for item in metrics:
                writer.writerow({key: item.get(key, "") for key in keys})


def print_data_preflight(pde: str, noise: float, data_root: Path) -> None:
    data_path = scenario_data_path(pde, noise, data_root)
    manifest_path = scenario_manifest_path(pde, noise, data_root)
    print(f"[data] {pde} {noise_tag(noise)}")
    print(f"  npz: {data_path}")
    print(f"  manifest: {manifest_path}")
    for path in preview_paths(pde, noise, data_root):
        if path.exists():
            print(f"  preview: {path}")
    if not data_path.exists():
        raise FileNotFoundError(f"Missing {data_path}. Run generate_manuscript_data.py first.")


def append_attempt_result(results: list[dict], *, attempt: AttemptSpec, exit_code: int, elapsed: float, root: Path, metric: dict | None) -> None:
    results.append(
        {
            "attempt": attempt.name,
            "exit_code": exit_code,
            "elapsed_seconds": elapsed,
            "root": str(root),
            "params": asdict(attempt),
            "metric": metric,
            "TPR": float(metric.get("TPR", "nan")) if metric else None,
            "status": metric.get("status") if metric else "",
            "final_support": metric.get("final_support") if metric else "",
        }
    )
