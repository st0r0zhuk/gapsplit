# Reproducing the GapSplit benchmark

The [figure](cumulative.png) shows one paired run of 20,000 draws on the
95-reaction *E. coli* core model bundled with COBRApy. Sampling took
1,405.26 seconds with [the original sampler](https://github.com/jensenlab/gapsplit/commit/75f5f6425716b2d41c6e7e760d2b91ba71bb2554)
and 322.17 seconds with [the index](https://github.com/st0r0zhuk/gapsplit/commit/9fab0a31b9247aa320037a3a59fef676629249aa).
The speedup depends on the model, number of draws, solver and hardware.

## Redraw the figure

Run the following command from the repository root with NumPy and Matplotlib
installed. [The plotting script](plot.py) uses the [400 measured checkpoints](data/time_by_draw.csv)
and the [full run times](data/comparison.json). This step needs no solver.

```sh
python3 python/benchmark/plot.py --output cumulative.png
```

## Run the comparison

Use a full Git checkout with both commits above, GNU Make and an
OpenMP-capable C++14 compiler (`g++`). From the repository root, install the
[benchmark dependencies](requirements.txt) in an
[activated Python environment](../../README.md#python).

```sh
python -m pip install -r python/benchmark/requirements.txt
```

This includes the sampler dependencies, CPLEX and Matplotlib. The measurements
used Linux on AMD EPYC, Python 3.10.14, COBRApy 0.32.1, CPLEX 22.2.0.0,
NumPy 1.26.4 and pandas 2.2.3.

[The benchmark script](run.py) reads both revisions from Git and builds the
index in a temporary directory. The first call below checks 100 draws per
sampler. The second runs the full comparison. Adjust the CPU list to
13 available CPUs on your machine and use a new output directory for each run.

```sh
export PYTHONHASHSEED=42 OMP_NUM_THREADS=13 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

taskset -c 1-13 python3 python/benchmark/run.py --check check-results
taskset -c 1-13 python3 python/benchmark/run.py full-results
python3 python/benchmark/plot.py full-results --output rerun.png
```

## What the test measures

- Both samplers start with a fresh model copy and the same bounds from flux
  variability analysis. Python, NumPy and CPLEX start at seed 42. CPLEX uses
  deterministic parallel mode with a 13-thread limit.
- The indexed sampler runs first, followed by the original. Each runs
  continuously. The reporting clock records cumulative time and the duration
  of each block of 50 accepted draws. Full times include index construction,
  solver calls and returning the sample table. They exclude compilation,
  loading the model and computing the shared bounds.
- The test compares the draw and reaction labels, every 64-bit flux value
  in order and the final NumPy random state. It writes `comparison.json` and
  `time_by_draw.csv` in the output directory and exits with an error on a
  mismatch. Timings and solver results can vary across systems.
