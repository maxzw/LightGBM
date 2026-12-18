# ruff: noqa: D103, PLC0415, PLR0402, T201
"""Benchmark #7592 (unified dtype validation, pyarrow-backed pandas dtypes) against main.

Compares LightGBM built from ``main`` (the merge base of #7592) with LightGBM built from this branch.
Each variant is installed in its own Python environment.

    python .vscode/dtype_validation_benchmark.py --input pandas-arrow --rows 2000000 --repeats 9 --csv out.csv

Inputs: ``pandas`` (NumPy-backed), ``pandas-arrow`` (pyarrow-backed dtypes, numeric scenarios only, because
pyarrow-backed categoricals aren't supported yet), ``polars`` and ``pyarrow``. The label and weight are passed in
the same library as the features, because #7592 also changes how fields are validated and converted.

Every measurement runs in a fresh interpreter and runs are interleaved in random order. Each one reports the
peak RSS (sampled every 1 ms), the extra RSS (peak minus the RSS at the start of the call) and wall time of
``Dataset.construct()`` (including setting label and weight) and ``Booster.predict()``, plus a model hash: the
script fails if the two variants train different models. A variant that rejects the input (``main`` rejects
pyarrow-backed pandas dtypes) is reported as unsupported.
"""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import random
import statistics
import subprocess
import sys

PATHS = ["main", "pr"]
INPUTS = ["pandas", "pandas-arrow", "polars", "pyarrow"]

# name: (float64 cols, int64 cols, unordered categorical cols, ordered categorical cols, categories per column)
# f = float64, i = int64, c = unordered categorical, o = ordered categorical, k = number of categories (if not 50)
SCENARIOS = {
    "f20": (20, 0, 0, 0, 50),
    "f20_i5": (20, 5, 0, 0, 50),
    "f100": (100, 0, 0, 0, 50),  # wide frame: validation runs per column
    "f20_c5": (20, 0, 5, 0, 50),
    "f20_o5": (20, 0, 0, 5, 50),
    "f20_i5_c5": (20, 5, 5, 0, 50),
    "f2_c20": (2, 0, 20, 0, 50),
    "f20_c5_k300": (20, 0, 5, 0, 300),
}
NULL_FRACTION = 0.05  # share of missing values in the categorical columns

# (result key, unit, column width of the printed table)
METRICS = [
    ("construct_mb", "MB", 24),
    ("construct_extra_mb", "MB", 24),
    ("construct_s", "s", 22),
    ("predict_mb", "MB", 24),
    ("predict_extra_mb", "MB", 24),
    ("predict_s", "s", 22),
]


def scenarios_for(input_type: str) -> list:
    if input_type == "pandas-arrow":
        return [s for s, (_, _, n_cat, n_ord, _) in SCENARIOS.items() if n_cat == 0 and n_ord == 0]
    return list(SCENARIOS)


def child(scenario: str, rows: int, threads: int, input_type: str) -> None:
    import gc
    import threading
    import time

    import numpy as np
    import pandas as pd
    import psutil

    import lightgbm as lgb

    n_float, n_int, n_cat, n_ord, n_categories = SCENARIOS[scenario]
    rng = np.random.default_rng(42)
    categories = [f"v{j}" for j in range(n_categories)]

    def categorical(ordered):
        codes = rng.integers(0, n_categories, rows)
        codes[rng.random(rows) < NULL_FRACTION] = -1
        return pd.Categorical.from_codes(codes, categories, ordered=ordered)

    cols = {f"f{i}": rng.normal(size=rows) for i in range(n_float)}
    cols.update({f"i{i}": rng.integers(0, 1000, rows) for i in range(n_int)})
    cols.update({f"c{i}": categorical(ordered=False) for i in range(n_cat)})
    cols.update({f"o{i}": categorical(ordered=True) for i in range(n_ord)})
    df = pd.DataFrame(cols)
    del cols
    y = pd.Series(rng.normal(size=rows), name="label")
    w = pd.Series(rng.uniform(0.5, 1.5, size=rows), name="weight")

    if input_type == "pandas-arrow":
        df = df.convert_dtypes(dtype_backend="pyarrow")
        y = y.convert_dtypes(dtype_backend="pyarrow")
        w = w.convert_dtypes(dtype_backend="pyarrow")
    elif input_type == "polars":
        import polars as pl

        # polars would otherwise read ordered pandas categoricals as unordered
        df = pl.from_pandas(df).with_columns(pl.col(f"o{i}").cast(pl.Enum(categories)) for i in range(n_ord))
        y, w = pl.from_pandas(y), pl.from_pandas(w)
    elif input_type == "pyarrow":
        import pyarrow as pa

        df = pa.Table.from_pandas(df, preserve_index=False)
        y, w = pa.chunked_array([y.to_numpy()]), pa.chunked_array([w.to_numpy()])

    def head(obj, n):
        if input_type in ("pandas", "pandas-arrow"):
            return obj.iloc[:n]
        return obj.slice(0, n)

    params = {
        "verbose": -1,
        "max_bin": 63,
        "num_threads": threads,
        "force_col_wise": True,
        "seed": 0,
        "deterministic": True,
    }
    try:
        lgb.Dataset(head(df, 1000), head(y, 1000), weight=head(w, 1000), params=params).construct()
    except Exception as err:  # noqa: BLE001
        print(json.dumps({"error": f"{type(err).__name__}: {str(err).splitlines()[0]}"}))
        return

    proc = psutil.Process()

    def measure(fn):
        gc.collect()
        baseline = proc.memory_info().rss
        peak, stop = baseline, threading.Event()

        def sample():
            nonlocal peak
            while not stop.is_set():
                peak = max(peak, proc.memory_info().rss)
                time.sleep(0.001)

        sampler = threading.Thread(target=sample)
        sampler.start()
        start = time.perf_counter()
        result = fn()
        elapsed = time.perf_counter() - start
        stop.set()
        sampler.join()
        return result, max(peak, proc.memory_info().rss) / 2**20, baseline / 2**20, elapsed

    ds, construct_mb, construct_base_mb, construct_s = measure(
        lambda: lgb.Dataset(df, y, weight=w, params=params, free_raw_data=False).construct()
    )
    bst = lgb.train(params, ds, num_boost_round=5)
    _, predict_mb, predict_base_mb, predict_s = measure(lambda: bst.predict(df))
    model_hash = hashlib.sha1(bst.model_to_string().split("parameters:")[0].encode()).hexdigest()[:12]
    result = {
        "construct_mb": construct_mb,
        "construct_extra_mb": construct_mb - construct_base_mb,
        "construct_s": construct_s,
        "predict_mb": predict_mb,
        "predict_extra_mb": predict_mb - predict_base_mb,
        "predict_s": predict_s,
        "model_hash": model_hash,
    }
    print(json.dumps(result))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, default=2_000_000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--input", choices=INPUTS, default="pandas")
    parser.add_argument("--csv", help="also write raw runs to this CSV file")
    parser.add_argument("--python-main", default=sys.executable, help="Python with LightGBM built from main")
    parser.add_argument("--python-pr", default=sys.executable, help="Python with LightGBM built from this branch")
    parser.add_argument("--child", metavar="SCENARIO", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.child:
        child(args.child, args.rows, args.threads, args.input)
        return

    scenarios = scenarios_for(args.input)
    jobs = [(path, scenario) for scenario in scenarios for path in PATHS for _ in range(args.repeats)]
    random.Random(0).shuffle(jobs)
    # polars' jemalloc keeps freed memory around and reuses it, which hides allocations from the RSS measurement
    env = {**os.environ, "_RJEM_MALLOC_CONF": "dirty_decay_ms:0,muzzy_decay_ms:0"}
    runs = []
    for i, (path, scenario) in enumerate(jobs, 1):
        python = {"main": args.python_main, "pr": args.python_pr}[path]
        cmd = [python, "-I", __file__, "--child", scenario]
        cmd += ["--rows", str(args.rows), "--threads", str(args.threads), "--input", args.input]
        out = subprocess.run(cmd, capture_output=True, text=True, check=True, env=env)
        runs.append({"path": path, "scenario": scenario, **json.loads(out.stdout.strip().splitlines()[-1])})
        print(f"\r{i}/{len(jobs)} runs", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)

    if args.csv:
        fieldnames = list(dict.fromkeys(key for run in runs for key in run))
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(runs)

    library = "pandas" if args.input == "pandas-arrow" else args.input
    version = importlib.metadata.version(library)
    print(f"input={args.input} {library} {version} rows={args.rows:,} repeats={args.repeats} threads={args.threads}", end="")
    print("  (median [min-max])")
    titles = [
        "construct RSS",
        "construct extra RSS",
        "construct time",
        "predict RSS",
        "predict extra RSS",
        "predict time",
    ]
    print(
        f"{'scenario':12s} {'path':6s} " + " ".join(f"{t:>{w}s}" for t, (_, _, w) in zip(titles, METRICS, strict=True))
    )
    errors = {}
    for scenario in scenarios:
        for path in PATHS:
            rs = [r for r in runs if r["scenario"] == scenario and r["path"] == path]
            failed = [r for r in rs if "error" in r]
            if failed:
                errors[(scenario, path)] = failed[0]["error"]
                print(f"{scenario:12s} {path:6s} unsupported: {failed[0]['error']}")
                continue
            cells = []
            for key, unit, width in METRICS:
                values = [r[key] for r in rs]
                digits = 3 if unit == "s" else 1
                med, lo, hi = statistics.median(values), min(values), max(values)
                text = f"{med:.{digits}f}{unit} [{lo:.{digits}f}-{hi:.{digits}f}]"
                cells.append(f"{text:>{width}s}")
            print(f"{scenario:12s} {path:6s} " + " ".join(cells))

    different = [
        s for s in scenarios if len({r["model_hash"] for r in runs if r["scenario"] == s and "error" not in r}) > 1
    ]
    if different:
        sys.exit(f"main and pr trained different models for: {', '.join(different)}")
    if any(path == "pr" for _, path in errors):
        sys.exit("the pr variant rejected an input")


if __name__ == "__main__":
    main()
