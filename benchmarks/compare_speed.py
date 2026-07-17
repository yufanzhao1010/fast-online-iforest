"""Head-to-head throughput: reference oracle vs. compiled fast engine.

Same synthetic planted-anomaly stream, paper-default parameters
(tau=32, omega=2048, eta=32). Reports points/sec, speedup, and both
engines' ROC AUC as a semantics sanity check.
"""

import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score

from fast_oif import FastOnlineIForest, ReferenceOnlineIForest

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
D = int(sys.argv[2]) if len(sys.argv) > 2 else 8
PARAMS = dict(num_trees=32, window_size=2048, max_leaf_samples=32, seed=0)


def make_stream(n, d, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    y = (rng.random(n) < 0.02).astype(int)
    X[y == 1] += rng.choice([-6.0, 6.0], size=(int(y.sum()), d))
    return X, y


if __name__ == "__main__":
    X, y = make_stream(N, D)
    warm = slice(2048, None)

    # JIT warmup on a tiny throwaway stream so compile time isn't billed.
    FastOnlineIForest(**PARAMS).learn_score_batch(X[:64])

    results = {}
    for name, Engine in [("reference", ReferenceOnlineIForest),
                         ("fast", FastOnlineIForest)]:
        f = Engine(**PARAMS)
        t0 = time.perf_counter()
        scores = f.learn_score_batch(X)
        dt = time.perf_counter() - t0
        auc = roc_auc_score(y[warm], scores[warm])
        results[name] = (dt, N / dt, auc)
        print(f"{name:10s} {dt:8.2f}s  {N/dt:>10,.0f} pts/s   AUC {auc:.4f}")

    speedup = results["reference"][0] / results["fast"][0]
    print(f"\nspeedup: {speedup:.1f}x  "
          f"(AUC delta {abs(results['reference'][2]-results['fast'][2]):.4f})")
