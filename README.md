# gapsplit

Efficient random sampling for constraint-based (COBRA) models. `gapsplit` samples both convex (LP) and non-convex (MILP) models by targeting unexplored regions of the solution space.

GapSplit is available for [MATLAB](#matlab) and [Python](#python).

## Faster sampling in Python

The original sampler sorts all previous flux values before each attempt.
The [optional C++ index](python/README.md) keeps track of the widest gap
for each reaction. After a draw, it updates only the gap containing the
new value. Both methods use the same rule to choose the next target.

In one paired run on COBRApy’s *E. coli* core model, 20,000 draws took
**23 min 25 s** with the original sampler and **5 min 22 s** with the
index, a **4.36× speedup**. All 1,900,000 flux values matched bit for bit.

![Cumulative time for 20,000 draws. Original GapSplit took 23 min 25 s and indexed GapSplit took 5 min 22 s.](python/benchmark/cumulative.png)

Both runs used CPLEX, 13 cores and seed 42. We recorded elapsed time every
50 draws. [Reproduce the benchmark](python/benchmark/README.md) or
[download the timings](python/benchmark/data/time_by_draw.csv).

## Matlab

### Installation

Download the `gapsplit` repository and add the `matlab` directory to Matlab's path. `gapsplit` requires the [COBRA Toolbox](https://opencobra.github.io/cobratoolbox/stable/) with a QP solver (or MIQP solver to sample MILP models).

Test your `gapsplit` installation with the `test_gapsplit` script. (Be sure to initialize the COBRA Toolbox first.)
```matlab
>> initCobraToolbox
>> test_gapsplit
Calculating feasible ranges for variables. (0.45 seconds)
Targeting 1 primary and 1 secondary variables.
Sampling LP model with 10/10 unblocked variables (100.00%).

Samples   Coverage   MinGap   Median   MaxGap     Elapsed     Remaining   Infeasible
 10/100     77.47%   0.1879   0.2499   0.2502        0.04          0.37            0
 20/100     88.10%   0.0943   0.1250   0.1258        0.07          0.28            0
 30/100     89.45%   0.0624   0.1234   0.1241        0.10          0.24            0
 40/100     94.04%   0.0476   0.0626   0.0629        0.13          0.20            0
 50/100     94.38%   0.0463   0.0623   0.0627        0.16          0.16            0
 60/100     94.70%   0.0331   0.0607   0.0623        0.19          0.13            0
 70/100     95.77%   0.0312   0.0407   0.0612        0.23          0.10            0
 80/100     96.61%   0.0278   0.0319   0.0461        0.26          0.06            0
 90/100     96.72%   0.0238   0.0314   0.0455        0.29          0.03            0
100/100     97.03%   0.0236   0.0312   0.0313        0.32          0.00            0
```

### Using `gapsplit`

`gapsplit` is a single function called `gapsplit`. For more information, see `help gapsplit`.

### Sampling MILP models

`gapsplit` can sample non-convex models. The `gapsplit` function recognizes MILP models by the `vartype` field and uses the COBRA Toolbox MIQP solver.

To sample [TIGER](https://github.com/pauljensen/tiger), pass the model to `gapsplit` with the `'tiger'` option set to `true`. The TIGER model will be converted to a COBRA MILP model. TIGER needs to be installed for this conversion.

## Python

The Python sampler uses [COBRApy](https://opencobra.github.io/cobrapy).
Start with Python 3.10–3.12. From the repository root on Linux or macOS,
create a virtual environment and install the [sampler dependencies](requirements.txt).

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make -C python test
```

The last command needs Make and a C++14 compiler. It builds the index and
runs the solver-independent tests. The default sampling settings require
a solver that supports quadratic objectives. For the CPLEX example and
[benchmark](python/benchmark/README.md), use
`python -m pip install -r python/benchmark/requirements.txt`.
This also installs the sampler dependencies.

You can also run the sampler without compiling anything. By default, it uses
the index if available and sorts the previous samples otherwise. The setting
`gap_method="indexed"` requires the index, which is useful when timing a run.

See the [Python guide](python/README.md) for a working example, memory
requirements, parallel builds and a comparison with the original sampler.
The direct Gurobi option (`gurobi_direct=True`) works independently of the
gap calculation.

### Sampling LP or MPS files

The separate package installed by `pip install gapsplit` reads LP or MPS
files directly. To use the index in this branch, import the module from
the `python` directory in this checkout.

## Citation

Keaty TC, Jensen PA. **gapsplit: Efficient random sampling for non-convex constraint-based models.** *bioRxiv*.
