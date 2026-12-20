"""Time the original and indexed GapSplit samplers on COBRApy's E. coli model."""

import argparse
import csv
import gc
import hashlib
import importlib.resources
import importlib.util
import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time
import types
from unittest.mock import patch

import cobra
import numpy as np
import pandas as pd

ORIGINAL = "75f5f6425716b2d41c6e7e760d2b91ba71bb2554"
INDEXED = "9fab0a31b9247aa320037a3a59fef676629249aa"
SEED, CORES, STEP = 42, 13, 50


def unexpected_sort(*args, **kwargs):
    raise RuntimeError("The indexed run fell back to sorting")


def load_sampler(directory, revision, name):
    """Build and load the measured revision without switching branches."""
    directory.mkdir()
    files = ["gapsplit.py"]
    if revision == INDEXED:
        files += ["gap_index.cpp", "Makefile"]
    for filename in files:
        source = subprocess.check_output(
            ["git", "show", f"{revision}:python/{filename}"], cwd=Path(__file__).parent
        )
        (directory / filename).write_bytes(source)
    if revision == INDEXED:
        subprocess.run(["make", "OPENMP=1", "CXX=g++"], cwd=directory, check=True)

    spec = importlib.util.spec_from_file_location(name, directory / "gapsplit.py")
    module = importlib.util.module_from_spec(spec)
    # The original demo imports cobra.test, which recent COBRApy versions removed.
    with patch.dict(sys.modules, {"cobra.test": types.ModuleType("cobra.test")}):
        spec.loader.exec_module(module)
    if revision == INDEXED:
        module._load_index()  # Load the shared library before timing.
        module._maxgap = unexpected_sort
    return module


def configure(model):
    params = model.solver.problem.parameters
    params.threads.set(CORES)
    params.parallel.set(1)  # Deterministic parallel mode
    params.randomseed.set(SEED)
    return model


class ProgressClock:
    """The sampler reads its clock once at startup and once per report."""

    def __init__(self, stream):
        self.stream = stream
        self.writer = csv.writer(stream)
        self.writer.writerow(["draw", "elapsed_s", "increment_s"])
        self.points = []
        self.started = False

    def time(self):
        now = time.perf_counter_ns()
        if self.started:
            elapsed = now - self.start
            last = self.points[-1] if self.points else 0
            self.points.append(elapsed)
            draw = len(self.points) * STEP
            self.writer.writerow([draw, f"{elapsed/1e9:.9f}", f"{(elapsed-last)/1e9:.9f}"])
            self.stream.flush()
            if draw == STEP or draw % 500 == 0:
                print(f"{draw:,} draws in {elapsed/1e9:.3f} s", flush=True)
        self.started = True
        return now / 1e9


def sample(module, model, fva, draws, output):
    fresh = configure(model.copy())
    settings = dict(fva=fva.copy(), max_tries=3*draws, quiet=True, report_interval=STEP)
    if module.__name__ == "indexed":
        settings.update(gap_method="indexed", gap_threads=CORES)
    random.seed(SEED)
    np.random.seed(SEED)
    gc.collect()
    print(f"Running {module.__name__} GapSplit", flush=True)
    with (output / f"{module.__name__}_times.csv").open("x", newline="") as stream:
        clock = ProgressClock(stream)
        # Only the sampler's progress reports use this clock.
        with patch.object(module, "time", clock):
            clock.start = time.perf_counter_ns()
            table = module.gapsplit(fresh, draws, **settings)
            total = (time.perf_counter_ns() - clock.start) / 1e9
    state = np.random.get_state()
    values = np.ascontiguousarray(table.to_numpy())
    if (values.shape != (draws, len(model.reactions)) or values.dtype != np.float64
            or not np.isfinite(values).all() or not table.columns.equals(fva.index)
            or not table.index.equals(pd.RangeIndex(draws)) or len(clock.points) != draws // STEP):
        raise ValueError(f"Incomplete or invalid {module.__name__} run")
    return table, values, state, clock.points, total


def compare(original, indexed, output):
    a, x, ra, tx, original_s = original
    b, y, rb, ty, indexed_s = indexed
    with (output / "time_by_draw.csv").open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["draw", "original_elapsed_s", "optimized_elapsed_s",
                         "original_increment_s", "optimized_increment_s"])
        prev_a = prev_b = 0
        for i, (ta, tb) in enumerate(zip(tx, ty), 1):
            values = (ta, tb, ta-prev_a, tb-prev_b)
            writer.writerow([i*STEP] + [f"{v/1e9:.9f}" for v in values])
            prev_a, prev_b = ta, tb

    mismatches = int(np.count_nonzero(x.view(np.uint64) != y.view(np.uint64)))
    same_rng = ra[0] == rb[0] and np.array_equal(ra[1], rb[1]) and ra[2:] == rb[2:]
    same_labels = a.index.identical(b.index) and a.columns.identical(b.columns)
    summary = dict(
        draws=len(a), seed=SEED, cores=CORES, original_s=original_s, optimized_s=indexed_s,
        speedup=original_s/indexed_s, fluxes=x.size, mismatches=mismatches,
        max_abs_difference=float(np.max(np.abs(x-y))), same_labels=same_labels,
        same_rng=same_rng, exact=bool(same_rng and same_labels and not mismatches),
        original_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
        optimized_sha256=hashlib.sha256(y.tobytes()).hexdigest(),
    )
    text = json.dumps(summary, indent=2, allow_nan=False)
    (output / "comparison.json").write_text(text + "\n")
    print(text)
    if not summary["exact"]:
        raise SystemExit("The samples, labels or final NumPy state differ")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for timings and comparison")
    parser.add_argument("--check", action="store_true", help="Run 100 draws instead of 20,000")
    args = parser.parse_args()
    draws = 100 if args.check else 20_000
    if args.output.exists():
        parser.error("Choose a new output directory to keep earlier measurements intact")

    with tempfile.TemporaryDirectory() as tmp:
        original = load_sampler(Path(tmp) / "original", ORIGINAL, "original")
        indexed = load_sampler(Path(tmp) / "indexed", INDEXED, "indexed")
        sbml = importlib.resources.files("cobra.data") / "textbook.xml.gz"
        model = cobra.io.read_sbml_model(str(sbml))
        model.solver = "cplex"
        configure(model)
        fva_model = configure(model.copy())
        fva = cobra.flux_analysis.flux_variability_analysis(
            fva_model, fva_model.reactions, fraction_of_optimum=0., processes=1
        )
        if (model.id != "e_coli_core" or len(model.reactions) != 95
                or fva.index.tolist() != [r.id for r in model.reactions]
                or not np.isfinite(fva.to_numpy()).all()):
            raise ValueError("Unexpected textbook model or FVA bounds")
        args.output.mkdir(parents=True)
        fast = sample(indexed, model, fva, draws, args.output)
        reference = sample(original, model, fva, draws, args.output)
        compare(reference, fast, args.output)


if __name__ == "__main__":
    main()
