"""Reproduce the Online-iForest paper's evaluation on real datasets.

Protocol (paper Section 5): tau=32, omega=2048, eta=32; each run shuffles
the dataset and streams it through the detector; metrics are ROC AUC over
the full stream and wall-clock time. The paper uses 30 runs; use --runs
to trade time for tightness.

Usage:
  python benchmarks/run_benchmark.py --datasets shuttle satellite \
      --runs 30 --engines fast reference --out results/benchmark.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import time

import numpy as np
from sklearn.metrics import roc_auc_score

import datasets as D
from fast_oif import FastOnlineIForest, ReferenceOnlineIForest

ENGINES = {"fast": FastOnlineIForest, "reference": ReferenceOnlineIForest}


def bench(Engine, X, y, runs, params, base_seed=0):
    aucs, times = [], []
    for r in range(runs):
        rng = np.random.default_rng(base_seed + r)
        idx = rng.permutation(len(X))
        Xs, ys = X[idx], y[idx]
        f = Engine(**params, seed=base_seed + r)
        t0 = time.perf_counter()
        scores = f.learn_score_batch(Xs)
        times.append(time.perf_counter() - t0)
        aucs.append(roc_auc_score(ys, scores))
    return np.array(aucs), np.array(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=D.PAPER_ORDER)
    ap.add_argument("--engines", nargs="+", default=["fast"],
                    choices=list(ENGINES))
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--num-trees", type=int, default=32)
    ap.add_argument("--window-size", type=int, default=2048)
    ap.add_argument("--max-leaf-samples", type=int, default=32)
    ap.add_argument("--out", default=os.path.join(
        os.path.dirname(__file__), "..", "results", "benchmark.csv"))
    args = ap.parse_args()

    params = dict(num_trees=args.num_trees, window_size=args.window_size,
                  max_leaf_samples=args.max_leaf_samples)

    # JIT warmup so the fast engine's first run isn't billed compile time
    FastOnlineIForest(**params).learn_score_batch(
        np.random.default_rng(0).normal(size=(256, 4)))

    rows = []
    for name in args.datasets:
        print(f"[{name}]")
        X, y = D.load(name)
        print(f"  n={X.shape[0]:,} d={X.shape[1]} "
              f"anomalies={int(y.sum()):,} ({100*y.mean():.1f}%)")
        for eng in args.engines:
            aucs, times = bench(ENGINES[eng], X, y, args.runs, params)
            rows.append(dict(
                dataset=name, engine=eng, n=X.shape[0], d=X.shape[1],
                runs=args.runs, auc_mean=aucs.mean(), auc_std=aucs.std(),
                time_mean=times.mean(), time_std=times.std(),
                throughput=X.shape[0] / times.mean()))
            print(f"  {eng:10s} AUC {aucs.mean():.4f} +- {aucs.std():.4f}   "
                  f"{times.mean():6.2f}s/run   "
                  f"{X.shape[0]/times.mean():>10,.0f} pts/s")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
