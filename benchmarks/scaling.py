"""Thread-scaling benchmark for the fast engine (run on a multi-core box).

Trees are embarrassingly parallel; scores are bit-identical for any thread
count (per-tree RNG streams + fixed-order reduction). Reports throughput
vs. threads. Usage: python benchmarks/scaling.py [n_points] [dim]
"""

import sys
import time

import numba
import numpy as np

from fast_oif import FastOnlineIForest

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200_000
D = int(sys.argv[2]) if len(sys.argv) > 2 else 8
PARAMS = dict(num_trees=32, window_size=2048, max_leaf_samples=32, seed=0)

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.normal(size=(N, D))
    FastOnlineIForest(**PARAMS).learn_score_batch(X[:256])  # JIT warmup

    max_threads = numba.config.NUMBA_NUM_THREADS
    base_scores = None
    for nt in [t for t in (1, 2, 4, 8, 16, 32) if t <= max_threads]:
        f = FastOnlineIForest(**PARAMS, n_jobs=nt)
        t0 = time.perf_counter()
        scores = f.learn_score_batch(X)
        dt = time.perf_counter() - t0
        if base_scores is None:
            base_scores = scores
            ident = True
        else:
            ident = bool(np.array_equal(scores, base_scores))
        print(f"threads={nt:<3} {dt:7.2f}s  {N/dt:>10,.0f} pts/s  "
              f"identical_to_1_thread={ident}")
