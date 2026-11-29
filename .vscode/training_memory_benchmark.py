# ruff: noqa: D103, PLC0415, PLR0402, T201
"""Benchmark memory of Dataset construction and training for pandas input, before and after the combined changes.

``before`` forces the NumPy path and Int64 categorical codes (the previous behaviour), ``after`` uses the real code
paths (Arrow routing and small integer codes). Training uses default parameters.

    python .vscode/training_memory_benchmark.py --rows 2000000 --repeats 5 --csv out.csv

Every measurement runs in a fresh interpreter and runs are interleaved in random order. RSS is sampled every 2 ms.
Each run reports the RSS at the start (input frame in memory), the peak during ``Dataset.construct()``, the RSS right
after construction, the peak and median RSS during ``lgb.train()``, wall times, and a model hash.
"""

import argparse
import csv
import hashlib
import json
import random
import statistics
import subprocess
import sys

PATHS = ["before", "after"]

# name: (float64 cols, unordered categorical cols)
SCENARIOS = {
    "f20": (20, 0),  # control: no categoricals, both paths must be identical
    "f20_c5": (20, 5),
    "f2_c20": (2, 20),
    "c20": (0, 20),
}
NUM_CATEGORIES = 50
NULL_FRACTION = 0.05

# (result key, unit, column width of the printed table)
METRICS = [
    ("start_mb", "MB", 24),
    ("construct_peak_mb", "MB", 24),
    ("after_construct_mb", "MB", 24),
    ("train_peak_mb", "MB", 24),
    ("train_median_mb", "MB", 24),
    ("construct_s", "s", 22),
    ("train_s", "s", 22),
]


def child(path: str, scenario: str, rows: int) -> None:
    import gc
    import threading
    import time

    import narwhals.stable.v2 as nw
    import numpy as np
    import pandas as pd
    import psutil

    import lightgbm as lgb
    import lightgbm.basic as basic

    n_float, n_cat = SCENARIOS[scenario]
    rng = np.random.default_rng(42)
    categories = [f"v{j}" for j in range(NUM_CATEGORIES)]
    cols = {f"f{i}": rng.normal(size=rows) for i in range(n_float)}
    for i in range(n_cat):
        codes = rng.integers(0, NUM_CATEGORIES, rows)
        codes[rng.random(rows) < NULL_FRACTION] = -1
        cols[f"c{i}"] = pd.Categorical.from_codes(codes, categories)
    df = pd.DataFrame(cols)
    del cols
    y = rng.normal(size=rows)

    if path == "before":
        assert hasattr(basic, "_use_numpy_for_pandas")
        assert hasattr(basic, "_categorical_code_dtype")
        basic._use_numpy_for_pandas = lambda _data: True
        basic._categorical_code_dtype = lambda _num_categories: nw.Int64

    proc = psutil.Process()
    phase = "construct"
    peaks = {"construct": 0, "train": 0}
    train_samples = []
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            rss = proc.memory_info().rss
            peaks[phase] = max(peaks[phase], rss)
            if phase == "train":
                train_samples.append(rss)
            time.sleep(0.002)

    gc.collect()
    start = proc.memory_info().rss
    peaks["construct"] = start
    sampler = threading.Thread(target=sample)
    sampler.start()

    t0 = time.perf_counter()
    ds = lgb.Dataset(df, y, params={"verbose": -1}).construct()
    construct_s = time.perf_counter() - t0
    gc.collect()
    after_construct = proc.memory_info().rss

    phase = "train"
    t0 = time.perf_counter()
    bst = lgb.train({"verbose": -1}, ds)
    train_s = time.perf_counter() - t0
    stop.set()
    sampler.join()

    mb = 2**20
    result = {
        "start_mb": start / mb,
        "construct_peak_mb": peaks["construct"] / mb,
        "after_construct_mb": after_construct / mb,
        "train_peak_mb": max(peaks["train"], proc.memory_info().rss) / mb,
        "train_median_mb": statistics.median(train_samples or [after_construct]) / mb,
        "construct_s": construct_s,
        "train_s": train_s,
        "model_hash": hashlib.sha1(bst.model_to_string().split("parameters:")[0].encode()).hexdigest()[:12],
    }
    print(json.dumps(result))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=int, default=2_000_000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--csv", help="also write raw runs to this CSV file")
    parser.add_argument("--child", nargs=2, metavar=("PATH", "SCENARIO"), help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.child:
        child(args.child[0], args.child[1], args.rows)
        return

    jobs = [(path, scenario) for scenario in SCENARIOS for path in PATHS for _ in range(args.repeats)]
    random.Random(0).shuffle(jobs)
    runs = []
    for i, (path, scenario) in enumerate(jobs, 1):
        cmd = [sys.executable, "-I", __file__, "--child", path, scenario, "--rows", str(args.rows)]
        out = subprocess.run(cmd, capture_output=True, text=True, check=True)
        runs.append({"path": path, "scenario": scenario, **json.loads(out.stdout.strip().splitlines()[-1])})
        print(f"\r{i}/{len(jobs)} runs", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)

    if args.csv:
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(runs[0]))
            writer.writeheader()
            writer.writerows(runs)

    print(f"input=pandas rows={args.rows:,} repeats={args.repeats}  (median [min-max])")
    titles = ["start RSS", "construct peak", "after construct", "train peak", "train median", "construct", "train"]
    print(
        f"{'scenario':10s} {'path':7s} " + " ".join(f"{t:>{w}s}" for t, (_, _, w) in zip(titles, METRICS, strict=True))
    )
    for scenario in SCENARIOS:
        for path in PATHS:
            rs = [r for r in runs if r["scenario"] == scenario and r["path"] == path]
            cells = []
            for key, unit, width in METRICS:
                values = [r[key] for r in rs]
                text = f"{statistics.median(values):.1f}{unit} [{min(values):.1f}-{max(values):.1f}]"
                cells.append(f"{text:>{width}s}")
            print(f"{scenario:10s} {path:7s} " + " ".join(cells))
        hashes = {r["model_hash"] for r in runs if r["scenario"] == scenario}
        print(f"{scenario:10s} models identical across runs and paths: {len(hashes) == 1}")


if __name__ == "__main__":
    main()
