"""Sample COBRA models by targeting gaps between observed flux values."""

import ctypes
from functools import lru_cache
from pathlib import Path
import time
import weakref

import numpy as np
import pandas as pd
import cobra


def gapsplit(
        model, n, max_tries=None,
        primary='sequential', primary_tol=0.001,
        secondary_frac=0.05,
        fva=None,
        min_range=1e-5,
        enforce_range=True,
        report_interval=0.1,
        quiet=False,
        gurobi_direct=False, *,
        gap_method="auto", gap_threads=1):
    """Draw feasible flux samples from a COBRA model.

    For each reaction, GapSplit looks for the widest interval between
    observed fluxes, including the two ends of the feasible range. It aims
    for the midpoint of that interval when it targets the reaction.

    Parameters
    ----------
    model: cobra.Model
        The model to sample. Temporary changes to its reaction bounds
        and objective are restored after each attempt.
    n: integer
        Number of samples to generate.
    max_tries: integer, optional, default=None
        Sampling attempts that return infeasible or unbounded solutions are
        discarded. Thus the total number of optimizations may exceed `n` for
        difficult models. `max_tries` limits the total number of attempts. If
        None (default), gapsplit will continue until `n` feasible samples are
        found.
    primary: str, optional, default='sequential'
        Cycle through eligible reactions ('sequential'), choose one at
        random ('random'), or pick the reaction whose largest gap covers
        the greatest fraction of its feasible range ('max').
    primary_tol: float, optional, default=0.001
        Allow the primary flux to vary on either side of the midpoint by
        `primary_tol` times the gap width.
    secondary_frac: float or int, optional, default=0.05
        A fraction below 1 selects that share of all reactions, rounded
        down. Use 0 to disable secondary targets or a positive integer
        for a fixed count. The count cannot exceed the number of eligible
        reactions.
    fva: pandas.DataFrame, optional, default=None
        Supply a flux variability analysis (FVA) table in model reaction
        order, with columns named `minimum` and `maximum`. By default,
        GapSplit calculates these bounds before sampling.
    min_range: float, optional, default=1e-5
        Only target reactions whose feasible range is at least this wide.
    enforce_range: boolean, optional, default=True
        Clip fluxes to their FVA bounds to account for solver tolerances.
    report_interval: float or int, optional, default=0.1
        Print progress every few samples. A fraction of `n` is rounded down
        to a whole number of samples. For example, 0.1 reports every 100
        samples when `n=1000`. Zero disables progress rows.
    quiet: boolean, optional, default=False
        Set to true to suppress GapSplit status updates.
    gurobi_direct: boolean, optional, default=False
        Call Gurobi directly. Requires gurobipy and a model configured
        with the Gurobi solver.
    gap_method: {"auto", "indexed", "sort"}, default="auto"
        "auto" uses the compiled index when possible and falls back to
        sorting. "indexed" requires the library, finite positive ranges
        and `enforce_range=True`. "sort" sorts all past fluxes on each
        attempt, as in the original sampler.
    gap_threads: int, default=1
        Number of threads for updating reaction gaps in an OpenMP build
        (1 to 256). Serial builds use one thread. This setting leaves the
        solver's thread count and the order of samples unchanged.

    Returns
    -------
    pandas.DataFrame
        Each row is an accepted sample and each column is a reaction.
        The result can have fewer than `n` rows if `max_tries` is reached.
    """

    if quiet:
        report = lambda s: None
    else:
        report = lambda s: print(s)

    reactions = model.reactions

    if fva is None:
        report("Calculating feasible ranges using FVA.")
        fva = cobra.flux_analysis.flux_variability_analysis(
                model, reactions, fraction_of_optimum=0.0)
    else:
        report("Using supplied FVA ranges.")

    if secondary_frac >= 1.0:
        n_secondary = secondary_frac
    else:
        n_secondary = np.floor(secondary_frac * len(model.reactions)).astype(int)

    # only split reactions with feasible range >= min_range
    idxs = (fva.maximum - fva.minimum >= min_range).to_numpy().nonzero()[0]
    weights = (1/(fva.maximum - fva.minimum)**2).to_numpy()

    report("Targeting {}/{} unblocked primary variables.".format(len(idxs), len(model.reactions)))
    report("Targeting {} secondary variables.".format(n_secondary))

    report_header, report_format = _make_report_header(n)
    report("\n" + report_header)
    if report_interval < 1.0:
        report_interval = np.floor(report_interval * n).astype(int)

    if gurobi_direct:
        grb_model = _reduce_gurobi(model)

    samples = np.zeros((n, len(model.reactions)))
    index = _make_index(gap_method, fva, idxs, n, gap_threads, enforce_range)
    k = 0
    infeasible_count = 0
    if primary == 'sequential':
        # primary_var will increment
        primary_var = -1
    try_ = 0
    start_time = time.time()
    while True:
        if max_tries is not None and try_ >= max_tries:
            break
        try_ += 1
        if index is None:
            relative, target, width = _maxgap(samples[:k, idxs], fva.iloc[idxs, :])
        else:
            relative, target, width = index.query()
        if primary == 'max':
            primary_var = np.argmax(relative)
        elif primary == 'random':
            primary_var = np.random.choice(len(idxs), 1).astype(int)[0]
        elif primary == 'sequential':
            primary_var += 1
            if primary_var >= len(idxs):
                primary_var = 0

        primary_target = target[primary_var]
        primary_lb = primary_target - primary_tol*width[primary_var]
        primary_ub = primary_target + primary_tol*width[primary_var]

        secondary_vars = np.random.choice(len(idxs), n_secondary, replace=False)
        secondary_targets = target[secondary_vars]
        secondary_weights = weights[idxs[secondary_vars]]

        if gurobi_direct:
            new_sample = _generate_sample_gurobi_direct(
                grb_model, idxs[primary_var], primary_lb, primary_ub,
                idxs[secondary_vars], secondary_targets, secondary_weights)
        else:
            new_sample = _generate_sample(
                model, idxs[primary_var], primary_lb, primary_ub,
                idxs[secondary_vars], secondary_targets, secondary_weights)
        if new_sample is not None:
            if enforce_range:
                new_sample[new_sample > fva.maximum] = fva.maximum[new_sample > fva.maximum]
                new_sample[new_sample < fva.minimum] = fva.minimum[new_sample < fva.minimum]

            samples[k,:] = new_sample
            # Use the exact values stored in the sample table after clipping.
            if index is not None:
                try:
                    index.add(samples[k, idxs])
                except ValueError:
                    if gap_method == "indexed":
                        raise
                    index = None  # The full history is still available.
            k += 1
            if report_interval and k % report_interval == 0:
                elapsed = time.time() - start_time
                remaining = elapsed / k * (n - k)
                report(report_format.format(
                        i=k, n=n, cov=100*(1-np.mean(relative)),
                        min=np.min(relative), med=np.median(relative),
                        max=np.max(relative), ela=elapsed, rem=remaining,
                        inf=infeasible_count))
        else:
            infeasible_count += 1

        if k >= n: break

    if k < n:
        # max_tries reached; return fewer than n samples
        samples = samples[:k,:]

    return pd.DataFrame(data=samples,columns=fva.maximum.index)


def _generate_sample(
        model, primary_var, primary_lb, primary_ub,
        secondary_vars=None, secondary_targets=None, secondary_weights=None):
    """Formulate a [MI]QP to find a single solution."""
    with model:
        model.reactions[primary_var].lower_bound = primary_lb
        model.reactions[primary_var].upper_bound = primary_ub

        if secondary_vars is not None:
            quad_exp = 0
            for i, sec in enumerate(secondary_vars):
                diff = model.problem.Variable('difference_{}'.format(sec))
                cons = model.problem.Constraint(
                    model.reactions[sec].flux_expression - diff,
                    lb=secondary_targets[i], ub=secondary_targets[i])
                model.add_cons_vars([diff, cons])
                quad_exp += secondary_weights[i] * diff**2
            quad_obj = model.problem.Objective(quad_exp, direction='min')
            model.objective = quad_obj
        else:
            model.objective = model.problem.Objective(0)

        solution = model.optimize()
        if solution.status != 'optimal':
            return None
        else:
            return solution.fluxes


def _generate_sample_gurobi_direct(
        model, primary_var, primary_lb, primary_ub,
        secondary_vars=None, secondary_targets=None, secondary_weights=None):
    """Solve the model directly with the gurobipy interface.

    The model from _reduce_gurobi has one variable per reaction. Set the
    objective directly and read all fluxes in one call. Return None if
    Gurobi cannot find an optimal solution.
    """

    import gurobipy as grb
    # model is a copy of the grb model (from cobra_model._solver.problem)
    vars = model.getVars()
    primary = vars[primary_var]
    prev_lb = primary.getAttr("lb")
    prev_ub = primary.getAttr("ub")
    primary.setAttr("lb", primary_lb)
    primary.setAttr("ub", primary_ub)

    if secondary_vars is not None:
        qobj = grb.QuadExpr(0)
        sec_vars = [vars[i] for i in secondary_vars]
        qobj.addTerms(secondary_weights, sec_vars, sec_vars)
        qobj.addTerms(-2*secondary_weights*secondary_targets, sec_vars)
        model.setObjective(qobj, sense=grb.GRB.MINIMIZE)
    else:
        model.setObjective(grb.LinExpr(0))

    model.optimize()
    #if model.status == 3:
    #    print(model.status, primary_var, prev_lb, prev_ub, primary_lb, primary_ub)
    if model.status == 2:
        solution = np.array(model.getAttr("X", vars))
    else:
        solution = None

    # reset the bounds on the primary target
    primary.setAttr("lb", prev_lb)
    primary.setAttr("ub", prev_ub)
    model.update()

    return solution


@lru_cache(maxsize=1)
def _load_index():
    path = Path(__file__).resolve().with_name("_gap_index.so")
    lib = ctypes.CDLL(str(path))
    vector = np.ctypeslib.ndpointer(np.float64, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
    ptr, integer = ctypes.c_void_p, ctypes.c_int
    lib.gaps_new.argtypes = [integer, integer, integer, vector, vector]
    lib.gaps_new.restype = ptr
    lib.gaps_add.argtypes = [ptr, vector]
    lib.gaps_add.restype = integer
    lib.gaps_read.argtypes = [ptr, vector, vector]
    lib.gaps_read.restype = integer
    lib.gaps_free.argtypes = [ptr]
    lib.gaps_free.restype = None
    return lib


class _GapIndex:
    """One independent tree per eligible reaction, in FVA column order."""

    def __init__(self, low, high, capacity, threads):
        low = np.require(low, dtype=np.float64, requirements=["C", "A"])
        high = np.require(high, dtype=np.float64, requirements=["C", "A"])
        if low.ndim != 1 or high.shape != low.shape or not 0 < low.size < 2**31:
            raise ValueError("Invalid FVA dimensions")
        if not isinstance(capacity, (int, np.integer)) or not 0 < capacity < 2**31:
            raise ValueError("Invalid index capacity")
        self.span = high - low
        if not (np.isfinite(self.span) & (self.span > 0)).all():
            raise ValueError("The index needs finite positive FVA ranges")
        try:
            self.lib = _load_index()
        except AttributeError as exc:
            # ctypes raises AttributeError if a required symbol is missing.
            raise OSError("Incompatible gap index library") from exc
        self.handle = self.lib.gaps_new(low.size, int(capacity), int(threads), low, high)
        if not self.handle:
            raise MemoryError("Could not allocate the gap index")
        self._release = weakref.finalize(self, self.lib.gaps_free, self.handle)

    def add(self, row):
        if row.shape != self.span.shape:
            raise ValueError("Incorrect reaction count")
        error = self.lib.gaps_add(self.handle, row)
        if error == 3:
            raise ValueError("Sample outside the FVA interval or nonfinite")
        if error:
            raise RuntimeError("Gap index at capacity or closed")

    def query(self):
        left = np.empty_like(self.span)
        width = np.empty_like(self.span)
        if self.lib.gaps_read(self.handle, left, width):
            raise RuntimeError("Gap index closed")
        # Keep the original NumPy operation order for roundoff and ties.
        return width / self.span, left + width / 2, width


def _make_index(method, fva, idxs, n, threads, enforce_range):
    if method == "sort":
        return None
    if method not in ("auto", "indexed"):
        raise ValueError("gap_method must be 'auto', 'indexed' or 'sort'")
    if not isinstance(threads, (int, np.integer)) or not 1 <= threads <= 256:
        raise ValueError("gap_threads must be an integer from 1 to 256")
    try:
        # Without clipping, a new value can expand the observed range.
        if not enforce_range:
            raise ValueError("The indexed method requires enforce_range=True")
        bounds = fva.iloc[idxs, :]
        if any(np.result_type(x.to_numpy(), np.float64) != np.float64
               for x in (bounds.minimum, bounds.maximum)):
            raise ValueError("FVA precision is incompatible with the float64 index")
        return _GapIndex(bounds.minimum.to_numpy(), bounds.maximum.to_numpy(),
                         n, threads)
    except OSError as exc:
        if method == "indexed":
            raise RuntimeError("Cannot load the gap index. Run 'make' in python/ "
                               "and restart Python.") from exc
    except (ValueError, MemoryError):
        if method == "indexed":
            raise
    return None


def _maxgap(points, fva=None):
    # points has rows = samples, columns = variables

    # make a copy because we're going to sort the columns
    points = points.copy()
    if fva is not None:
        points = np.vstack((fva.minimum, points, fva.maximum))
    points.sort(0)

    gaps = points[1:,:] - points[0:-1,:]
    width = gaps.max(0)
    loc = gaps.argmax(0)
    left = np.zeros(width.size)
    for i in range(width.size):
        left[i] = points[loc[i],i]
    relative = width / (points[-1,:] - points[0,:])
    target = left + width/2

    return relative, target, width


def _make_report_header(maxN):
    """Return the header and format string for reporting coverage."""
    nw = len(str(maxN))
    frac_width = 2*nw + 1  # width of 300/1000
    frac_header = 'Sample'
    frac_format = '{i:' + str(nw) + 'd}/{n:' + str(nw) + 'd}'
    if frac_width < len(frac_header):
        pad = ''.join([' ' for _ in range(len(frac_header) - frac_width)])
        frac_format = pad + frac_format
    elif len(frac_header) < frac_width:
        pad = ''.join([' ' for _ in range(frac_width - len(frac_header))])
        frac_header = pad + frac_header
    hdr = frac_header + "   Coverage   MinGap   Median   MaxGap     Elapsed     Remaining   Infeasible"
    fmt = frac_format + "    {cov:6.2f}%   {min:6.4f}   {med:6.4f}   {max:6.4f}   {ela:9.2f}     {rem:9.2f}   {inf:10d}"
    return hdr, fmt


def _reduce_gurobi(cobra):
    """Modify the gurobi model object to improve sampling efficiency."""
    grb = cobra._solver.problem.copy()
    varnames = [var.VarName for var in grb.getVars()]
    for rxn in cobra.reactions:
        if rxn.reverse_id in varnames:
            for_var = grb.getVarByName(rxn.id)
            rev_var = grb.getVarByName(rxn.reverse_id)
            ub = for_var.getAttr("ub") - rev_var.getAttr("lb")
            lb = for_var.getAttr("lb") - rev_var.getAttr("ub")
            for_var.setAttr("ub", ub)
            for_var.setAttr("lb", lb)
            grb.remove(rev_var)

    # For some reason FVA leaves a variable 'fva_old_objective' in the grb
    # model object. We need to remove it so the number of variables match the
    # number of reactions.
    if 'fva_old_objective' in varnames:
        grb.remove(grb.getVarByName('fva_old_objective'))

    grb.update()
    return grb


if __name__ == '__main__':
    if hasattr(cobra.io, 'load_model'):
        model = cobra.io.load_model('textbook')
    else:
        import cobra.test
        model = cobra.test.create_test_model('textbook')
    gapsplit(model,100,primary="sequential")
