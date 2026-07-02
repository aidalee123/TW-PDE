from __future__ import annotations

import json
import time
from pathlib import Path

from manuscript_common import (
    RESULT_ROOT,
    aggregate_summaries,
    append_attempt_result,
    attempts_for,
    build_experiment_command,
    copy_accepted_outputs,
    noise_tag,
    parse_case_args,
    preview_paths,
    print_data_preflight,
    read_single_metric,
    run_command,
    write_json,
)


def run_one(
    *,
    pde: str,
    noise: float,
    data_root: Path,
    result_root: Path,
    device: str,
    seed: int,
    print_every: int,
    max_attempts: int = 0,
) -> dict:
    print_data_preflight(pde, noise, data_root)
    scenario_tag = f"{pde}__{noise_tag(noise)}"
    all_attempts = attempts_for(pde, noise)
    if max_attempts > 0:
        all_attempts = all_attempts[:max_attempts]
    attempt_results: list[dict] = []
    accepted_metric: dict | None = None
    accepted_attempt = ""
    accepted_root = result_root / "accepted" / pde / noise_tag(noise)

    for attempt in all_attempts:
        attempt_root = result_root / "attempts" / pde / noise_tag(noise) / attempt.name
        log_path = attempt_root / "run.log"
        command = build_experiment_command(
            pde=pde,
            noise=noise,
            attempt=attempt,
            result_root=attempt_root,
            data_root=data_root,
            device=device,
            seed=seed,
            print_every=print_every,
        )
        print(f"[run] {scenario_tag} attempt={attempt.name}", flush=True)
        start = time.perf_counter()
        exit_code = run_command(command, log_path)
        elapsed = time.perf_counter() - start
        metric = read_single_metric(attempt_root)
        append_attempt_result(
            attempt_results,
            attempt=attempt,
            exit_code=exit_code,
            elapsed=elapsed,
            root=attempt_root,
            metric=metric,
        )
        if metric:
            print(
                f"[metric] {scenario_tag} attempt={attempt.name} "
                f"TPR={metric.get('TPR')} status={metric.get('status')} support={metric.get('final_support')}",
                flush=True,
            )
        if exit_code == 0 and metric is not None and float(metric.get("TPR", 0.0)) >= 0.999999:
            accepted_metric = metric
            accepted_attempt = attempt.name
            copy_accepted_outputs(attempt_root, accepted_root)
            break

    summary = {
        "pde": pde,
        "noise": float(noise),
        "scenario": scenario_tag,
        "status": "accepted" if accepted_metric else "failed",
        "accepted_attempt": accepted_attempt,
        "accepted_root": str(accepted_root) if accepted_metric else "",
        "accepted_metric": accepted_metric,
        "attempts": attempt_results,
        "data_previews": [str(path) for path in preview_paths(pde, noise, data_root) if path.exists()],
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_json(result_root / "scenario_summaries" / f"{scenario_tag}.json", summary)
    aggregate_summaries(result_root)
    if not accepted_metric:
        raise SystemExit(f"{scenario_tag} did not reach TPR=1 after {len(all_attempts)} attempts")
    return summary


def main_for_pde(default_pde: str | None = None) -> None:
    args = parse_case_args(default_pde)
    pde = args.pde
    noises = args.noise if args.noise is not None else None
    if noises is None:
        from manuscript_common import NOISE_LEVELS

        noises = NOISE_LEVELS[pde]
    summaries = []
    for noise in noises:
        summaries.append(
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
        )
    print(json.dumps({"pde": pde, "summaries": summaries}, indent=2), flush=True)


def main() -> None:
    main_for_pde(None)


if __name__ == "__main__":
    main()
