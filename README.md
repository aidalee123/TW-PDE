# TW-PDE manuscript experiment package

This package contains the manuscript rerun scripts for the five reported benchmarks.
It is intended to be opened directly in PyCharm with the local Anaconda GPU environment.

## How to run

1. Open this folder in PyCharm:
   `C:\Users\15275\Desktop\TW_PDE_manuscript_package`
2. Set the project interpreter to the local GPU environment, for example:
   `C:\Users\15275\anaconda3\envs\GPU\python.exe`
3. Run one script under `experiments/`.

Each `*_simulation.py` script generates the simulated fields and preview figures for one benchmark.
Each `*_noise_*.py` script runs one benchmark at one noise level.
If the required simulated dataset is missing, the experiment script first generates it automatically.

## Noise protocol

- 1-D scalar benchmarks: `0%`, `25%`, `50%`
- Vorticity Navier--Stokes: `0%`, `10%`, `25%`
- Gray--Scott: `0%`, `10%`, `25%`

## Outputs

Simulated datasets are stored under:

`data/manuscript_rerun/<benchmark>/noise_xxx/`

Experiment outputs are stored under:

`results/0630_manuscript_rerun/`

The package does not include the five-run robustness experiment.

## Optional runtime controls

The default device is `cuda`.
To run on CPU, set the environment variable `TW_PDE_DEVICE=cpu`, or pass `--device cpu`.

To force a specific Python executable for subprocesses, set:

`PDE_RERUN_PYTHON=C:\Users\15275\anaconda3\envs\GPU\python.exe`
