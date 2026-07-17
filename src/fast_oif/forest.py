"""Public API for fast-oif: the optimized Online Isolation Forest engine.

``FastOnlineIForest`` implements the exact algorithm of Leveni et al.
(ICML 2024) on structure-of-arrays trees with Numba-compiled kernels
(see _kernels.py). Interface and semantics match ReferenceOnlineIForest;
only the RNG stream differs, so per-point scores are statistically
equivalent rather than bit-identical to the oracle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import _kernels as K

__all__ = ["FastOnlineIForest", "NodeView"]


@dataclass
class NodeView:
    """Read-only snapshot of one tree node, for tests and debugging.

    Mirrors the attribute set of reference.Node so the invariant test
    suite runs unchanged against either engine.
    """

    depth: int
    height: int
    split_dim: int | None
    split_val: float | None
    lower: np.ndarray | None
    upper: np.ndarray | None
    left: "NodeView | None" = None
    right: "NodeView | None" = None

    @property
    def is_leaf(self) -> bool:
        return self.split_dim is None


class FastOnlineIForest:
    """Fast Online Isolation Forest (drop-in optimized engine).

    Parameters mirror the paper and the reference implementation:
    num_trees (tau), window_size (omega), max_leaf_samples (eta), seed.
    Arrays are allocated lazily on the first batch (the data dimension d
    is not known before then); steady-state processing allocates nothing.
    """

    #: internal chunk length for the compiled driver (bounds the
    #: (num_trees x chunk) scratch depth matrix; not semantics-relevant)
    _CHUNK = 4096

    def __init__(
        self,
        num_trees: int = 32,
        window_size: int = 2048,
        max_leaf_samples: int = 32,
        seed: int | None = None,
        n_jobs: int | None = None,
    ):
        if window_size < max_leaf_samples:
            raise ValueError("window_size must be >= max_leaf_samples")
        self.num_trees = num_trees
        self.window_size = window_size
        self.max_leaf_samples = max_leaf_samples
        self.depth_limit = math.log2(window_size / max_leaf_samples)
        self._score_norm = max(self.depth_limit, 1e-12)
        # Node-pool capacity: strictly above the 4*(omega+1)/eta + 1 bound.
        self._capacity = 4 * math.ceil((window_size + 1) / max_leaf_samples) + 8
        self._seed = seed
        self._n_jobs = n_jobs
        self._dim: int | None = None

    # ------------------------------------------------------------------
    def _init_state(self, d: int) -> None:
        T, C = self.num_trees, self._capacity
        self._dim = d
        self._left = np.full((T, C), -1, dtype=np.int32)
        self._right = np.full((T, C), -1, dtype=np.int32)
        self._sdim = np.full((T, C), -1, dtype=np.int32)
        self._sval = np.zeros((T, C), dtype=np.float64)
        self._hgt = np.zeros((T, C), dtype=np.int64)
        self._dep = np.zeros((T, C), dtype=np.int32)
        self._lo = np.zeros((T, C, d), dtype=np.float64)
        self._hi = np.zeros((T, C, d), dtype=np.float64)
        self._has_sup = np.zeros((T, C), dtype=np.bool_)
        # Free list holds every id except the root (node 0).
        self._free_stack = np.zeros((T, C), dtype=np.int32)
        self._free_stack[:, : C - 1] = np.arange(C - 1, 0, -1, dtype=np.int32)
        self._free_count = np.full(T, C - 1, dtype=np.int64)
        root_rng = np.random.default_rng(self._seed)
        self._rng_state = root_rng.integers(
            1, 2**63 - 1, size=T, dtype=np.uint64
        )
        self._winbuf = np.zeros((self.window_size, d), dtype=np.float64)
        self._wcount = 0
        self._stack_bufs = np.zeros((T, C + 2), dtype=np.int32)
        self._overflow = np.zeros(1, dtype=np.int64)

    # ------------------------------------------------------------------
    def learn_score_batch(self, X: np.ndarray) -> np.ndarray:
        """Process a chunk of stream points; returns anomaly scores."""
        X = np.ascontiguousarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[None, :]
        if self._dim is None:
            self._init_state(X.shape[1])
        elif X.shape[1] != self._dim:
            raise ValueError(
                f"dimension mismatch: got {X.shape[1]}, expected {self._dim}"
            )
        if self._n_jobs is not None:
            import numba

            numba.set_num_threads(self._n_jobs)
        n = X.shape[0]
        scores = np.empty(n, dtype=np.float64)
        omega = self.window_size
        for start in range(0, n, self._CHUNK):
            xb = X[start : start + self._CHUNK]
            c0 = self._wcount
            S = np.concatenate([self._winbuf[:c0], xb])
            depth_arr = np.empty((self.num_trees, xb.shape[0]))
            K.process_chunk_trees(
                S, np.int64(c0), np.int64(omega), self._left, self._right,
                self._sdim, self._sval, self._hgt, self._dep, self._lo,
                self._hi, self._has_sup, self._free_stack, self._free_count,
                self._rng_state, np.int64(self.max_leaf_samples),
                self.depth_limit, depth_arr, self._stack_bufs,
                self._overflow,
            )
            K.reduce_scores(depth_arr, self._score_norm,
                            scores[start : start + xb.shape[0]])
            keep = min(omega, S.shape[0])
            self._winbuf[:keep] = S[S.shape[0] - keep :]
            self._wcount = keep
        if self._overflow[0]:
            raise RuntimeError(
                "node pool exhausted; this contradicts the capacity bound"
            )
        return scores

    def learn_score_one(self, x: np.ndarray) -> float:
        return float(self.learn_score_batch(np.asarray(x)[None, :])[0])

    # ------------------------------------------------------------------
    # Introspection (shared with the reference engine; used by tests)
    # ------------------------------------------------------------------
    @property
    def window_occupancy(self) -> int:
        return 0 if self._dim is None else self._wcount

    def tree_roots(self) -> list[NodeView]:
        if self._dim is None:
            return [NodeView(0, 0, None, None, None, None)
                    for _ in range(self.num_trees)]
        return [self._build_view(t, 0) for t in range(self.num_trees)]

    def _build_view(self, t: int, node: int) -> NodeView:
        leaf = self._left[t, node] == -1
        view = NodeView(
            depth=int(self._dep[t, node]),
            height=int(self._hgt[t, node]),
            split_dim=None if leaf else int(self._sdim[t, node]),
            split_val=None if leaf else float(self._sval[t, node]),
            lower=self._lo[t, node].copy() if self._has_sup[t, node] else None,
            upper=self._hi[t, node].copy() if self._has_sup[t, node] else None,
        )
        if not leaf:
            view.left = self._build_view(t, int(self._left[t, node]))
            view.right = self._build_view(t, int(self._right[t, node]))
        return view
