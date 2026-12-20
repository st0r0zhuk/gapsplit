# Incremental GapSplit for Python

This branch speeds up the largest-gap calculation in `gapsplit.py`. The
COBRApy and direct Gurobi solver routines are unchanged. The optional native
index applies to both paths, before the solver is called.

## Build and use

Run these commands from the `python` directory with Python 3, COBRApy, NumPy,
pandas, Make and a C++14 compiler available. Sampling with secondary targets
requires a quadratic programming solver.

```sh
make
make test
```

For parallel updates across reactions, use `make -B OPENMP=1` with an
OpenMP-capable compiler. On macOS, the default serial build works with
Apple Clang. Build on the machine that runs the sampler.

```python
import cobra
import numpy as np
from gapsplit import gapsplit

model = cobra.io.load_model("textbook")
model.solver = "cplex"  # Choose an installed QP solver.
np.random.seed(42)
samples = gapsplit(model, 20, gap_method="indexed", gap_threads=2)
```

The two new keyword arguments are optional.

| Setting | Behavior |
| --- | --- |
| `gap_method="auto"` | Default. Use the compiled index when available, otherwise use the original sort. |
| `gap_method="indexed"` | Require the compiled index. Raise an error if it cannot be used. |
| `gap_method="sort"` | Always use the original full-history calculation. |
| `gap_threads=1` | Number of reaction-update workers in an OpenMP build. Serial builds use one worker. |

The index needs finite positive ranges for eligible reactions and
`enforce_range=True`. Automatic mode can return to sorting using the stored
samples. No compiler is needed for the sorting path.

## How it works

The original lookup sorts all previous values for every eligible reaction on
every attempt. The index maintains an ordered tree of intervals per reaction.
Each node stores the widest interval in its subtree. An accepted, clipped
value splits its containing interval. Duplicates and failed attempts do not
alter the gaps. Equal widths favor the leftmost interval, matching the first
maximum in the sorted list. NumPy still computes the midpoint and relative
gap using the original arithmetic.

Updates take expected logarithmic time per reaction. The native index reserves
space for up to `n + 2` nodes per eligible reaction (typically 32 bytes per node)
in addition to the sample matrix. Samples are still generated sequentially.
The index uses no sampler randomness.

## Check against the original implementation

The default tests cover duplicate values, ties, different primary strategies,
failed attempts, clipping and fallback. To include a small solver comparison
against the original source, run from a Git checkout containing the upstream
commit, with CPLEX installed.

```sh
baseline=$(mktemp -d)
git show 75f5f6425716b2d41c6e7e760d2b91ba71bb2554:python/gapsplit.py > "$baseline/master.py"
GAPSPLIT_MASTER="$baseline/master.py" GAPSPLIT_SOLVER=cplex make test
```

The solver test shares one flux variability table between two fresh copies of
the 95-reaction textbook model. It resets NumPy to seed 42 for each 20-draw
run, requires the indexed path, then compares labels, all 1,900 float64 values
bit for bit and the final random state. On current COBRApy the test supplies
the original module's missing `cobra.test` import for its unused demo only.
The comparison covers this test case. Different solver versions can select
different solutions.
