# How GapSplit finds the next target

Suppose a reaction can carry a flux between 0 and 10. After a draw at 4,
the two gaps are 0 to 4 and 4 to 10. The second gap is wider, so the next
target for this reaction is its midpoint, 7. A draw at 7 splits that gap
in two. The widest gap is now 0 to 4, so the next target is 2.

The original sampler finds these gaps by sorting every previous draw for
each reaction on every attempt. The optional C++ index keeps the gaps in
order. It updates only the gap that contains the new value and remembers
which gap is widest. This saves more sorting work as the sample grows.

Both methods choose the leftmost gap in a tie. Repeated values leave the
gaps unchanged, and failed attempts add nothing to the index. The index
uses no random draws and leaves the solver calls in the same order.

## Try it

The example uses CPLEX for its quadratic objective. In an
[activated virtual environment](../README.md#python), run these commands
from the repository root with Make and a C++14 compiler available.

```sh
python -m pip install -r python/benchmark/requirements.txt
cd python
make
```

Start Python in the `python` directory.

```python
import cobra
import numpy as np
from gapsplit import gapsplit

model = cobra.io.load_model("textbook")
model.solver = "cplex"
np.random.seed(42)
samples = gapsplit(model, 20, gap_method="indexed")
print(samples.shape)  # 20 draws, 95 reactions
```

Use `gap_method` to choose how GapSplit finds gaps.

| Setting | When to use it |
| --- | --- |
| `"auto"` (default) | Use the index when possible. Fall back to sorting if the library is missing, incompatible or cannot handle the input. |
| `"indexed"` | Require the index. Use this for benchmarks so a fallback cannot go unnoticed. |
| `"sort"` | Use the original calculation. No compiler is needed. |

The index requires finite, positive ranges for the reactions being sampled.
Keep `enforce_range=True` so small solver deviations are clipped to the
bounds from flux variability analysis (FVA).

## Memory and threads

Each reaction has an ordered tree of gaps. A lookup reads the widest gap
from the root. Updating the tree typically takes logarithmic time in the
number of distinct values for that reaction.

The index reserves space for up to `n + 2` nodes per eligible reaction,
typically 32 bytes each. For 10,000 draws and 1,000 eligible reactions,
that is about 305 MiB in addition to the sample table. Use `gap_method="sort"`
to avoid this reservation.

The default build uses one thread. With an OpenMP compiler, run
`make OPENMP=1` and set `gap_threads` in the call to `gapsplit`, for example
`gap_threads=4`. Threads update different reactions within one draw.
The solver has its own thread settings. Restart Python after rebuilding
so it loads the new library.

## Check the results

Run these commands from the `python` directory. Each command builds the
library before testing it. Add `OPENMP=1` to test the parallel build.

* `make test` checks the index against the sorting code in this checkout.
  It covers ties, duplicate values, clipping, rejected attempts and missing
  libraries. The solver comparison is skipped by default.
* `make compare` also runs a small CPLEX comparison. It reads the original
  Python sampler from Git commit `75f5f64`, so the checkout needs that
  commit in its history. To select another installed quadratic solver,
  use `make compare SOLVER=gurobi`.

The comparison starts each sampler with a fresh copy of the textbook model,
the same FVA table and NumPy seed 42. It checks the row and column labels,
all 1,900 flux values bit for bit, and the final NumPy random state. A pass
establishes agreement for this example and solver setup. Different solvers
can return different solutions.
