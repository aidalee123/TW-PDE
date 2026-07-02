from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
HELPER_DIR = PROJECT_ROOT / "scripts" / "experiments" / "manuscript_rerun"
SRC_DIR = PROJECT_ROOT / "src"

for path in (HELPER_DIR, SRC_DIR):
    text = str(path)
    if text not in sys.path:
        sys.path.insert(0, text)

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from generate_manuscript_data import generate_one  # noqa: E402
from manuscript_common import DATA_ROOT, NOISE_LEVELS, RESULT_ROOT, noise_tag, preview_paths  # noqa: E402
from run_one_scenario import run_one  # noqa: E402


def parse_shared_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--result-root", type=Path, default=RESULT_ROOT)
    parser.add_argument("--device", default=os.environ.get("TW_PDE_DEVICE", "cuda"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--print-every", type=int, default=100)
    parser.add_argument("--max-attempts", type=int, default=0, help="0 means use all configured attempts.")
    parser.add_argument("--overwrite-data", action="store_true")
    return parser.parse_args()


def simulate_pde(pde: str) -> None:
    args = parse_shared_args()
    for noise in NOISE_LEVELS[pde]:
        path = generate_one(pde, float(noise), args.data_root, args.overwrite_data)
        print(f"[data] {pde} {noise_tag(noise)} -> {path}", flush=True)
        for preview in preview_paths(pde, float(noise), args.data_root):
            if preview.exists():
                print(f"[preview] {preview}", flush=True)


def run_experiment(pde: str, noise: float) -> None:
    args = parse_shared_args()
    data_path = generate_one(pde, float(noise), args.data_root, args.overwrite_data)
    print(f"[data-ready] {pde} {noise_tag(noise)} -> {data_path}", flush=True)
    run_one(
        pde=pde,
        noise=float(noise),
        data_root=args.data_root,
        result_root=args.result_root,
        device=args.device,
        seed=args.seed,
        print_every=args.print_every,
        max_attempts=args.max_attempts,
    )
