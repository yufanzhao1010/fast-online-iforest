"""Profile the reference Online-iForest to locate the computational cost.

Usage:  python benchmarks/profile_baseline.py [n_points] [dim]

Prints throughput and a cProfile breakdown, then a phase-level timing
split (learn vs forget vs score) measured with a lightly instrumented run.
"""

import cProfile
import io
import pstats
import sys
import time

import numpy as np

from fast_oif import ReferenceOnlineIForest

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
D = int(sys.argv[2]) if len(sys.argv) > 2 else 8
PARAMS = dict(num_trees=32, window_size=2048, max_leaf_samples=32, seed=0)


def make_stream(n, d, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    out = rng.random(n) < 0.02  # 2% anomalies
    X[out] += rng.choice([-6, 6], size=(out.sum(), d))
    return X


def run(X):
    f = ReferenceOnlineIForest(**PARAMS)
    for x in X:
        f.learn_score_one(x)


def phase_breakdown(X):
    f = ReferenceOnlineIForest(**PARAMS)
    t_learn = t_forget = t_score = 0.0
    for x in X:
        x = np.asarray(x, dtype=np.float64)
        f.window.append(x)
        t0 = time.perf_counter()
        for tree in f.trees:
            tree.learn_point(x)
        t1 = time.perf_counter()
        if len(f.window) > f.window_size:
            oldest = f.window.popleft()
            for tree in f.trees:
                tree.forget_point(oldest)
        t2 = time.perf_counter()
        sum(t.point_depth(x) for t in f.trees)
        t3 = time.perf_counter()
        t_learn += t1 - t0
        t_forget += t2 - t1
        t_score += t3 - t2
    total = t_learn + t_forget + t_score
    print(f"\nPhase breakdown over {len(X)} points "
          f"(tau={PARAMS['num_trees']}, omega={PARAMS['window_size']}, "
          f"eta={PARAMS['max_leaf_samples']}, d={X.shape[1]}):")
    for name, t in [("learn", t_learn), ("forget", t_forget), ("score", t_score)]:
        print(f"  {name:6s} {t:8.2f}s  ({100*t/total:5.1f}%)")


if __name__ == "__main__":
    X = make_stream(N, D)

    t0 = time.perf_counter()
    run(X)
    elapsed = time.perf_counter() - t0
    print(f"Reference implementation: {N} points x {D} dims in {elapsed:.2f}s "
          f"-> {N/elapsed:,.0f} points/sec")

    prof = cProfile.Profile()
    prof.enable()
    run(X)
    prof.disable()
    s = io.StringIO()
    pstats.Stats(prof, stream=s).sort_stats("cumulative").print_stats(12)
    print(s.getvalue())

    phase_breakdown(X)
