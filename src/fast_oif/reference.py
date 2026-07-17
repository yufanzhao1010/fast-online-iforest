"""Reference implementation of Online Isolation Forest (Online-iForest).

Faithful, deliberately simple transcription of the pseudocode in:

    F. Leveni, G. Weigert Cassales, B. Pfahringer, A. Bifet, G. Boracchi.
    "Online Isolation Forest." ICML 2024, PMLR 235:27288-27298.
    (arXiv:2505.09593)

This module is the *correctness oracle* for the optimized implementations in
this repository. It favors clarity over speed: trees are graphs of Python
node objects, traversals are recursive, and nothing is vectorized beyond
what the algorithm itself requires.

Notation (matching the paper):
    tau   - number of trees in the ensemble
    omega - sliding window size (number of most recent points remembered)
    eta   - max leaf samples: a leaf at depth k splits when its bin height
            reaches eta * 2**k
    delta - depth limit, log2(omega / eta)
    h     - bin height of a node (number of points that crossed it)
    R     - bin support of a node (minimal enclosing hyperrectangle)
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

__all__ = ["ReferenceOnlineIForest", "Node"]


def _c(n_points: float, eta: float) -> float:
    """Average-depth adjustment factor c(n, eta) = log2(n / eta).

    Used both to normalize anomaly scores (with n = omega) and to account
    for the unbuilt subtree below a leaf of height h (with n = h), in the
    spirit of the c(n) adjustment of the original Isolation Forest.
    Clamped at 0 for n <= eta.
    """
    if n_points <= eta:
        return 0.0
    return math.log2(n_points / eta)


@dataclass
class Node:
    """A bin of the multi-resolution histogram (one node of an Online-iTree).

    Attributes
    ----------
    depth : int
        Depth k of the node (root has k = 0).
    height : int
        Bin height h — the number of points that crossed this node.
    lower, upper : np.ndarray | None
        Bin support R as the minimal enclosing hyperrectangle
        [lower_i, upper_i] per dimension. ``None`` until the node has
        observed at least one point (or been initialized by a split).
    split_dim, split_val : int | float | None
        Split information (q, p). ``None`` for leaves.
    left, right : Node | None
        Child nodes. ``None`` for leaves.
    """

    depth: int
    height: int = 0
    lower: np.ndarray | None = None
    upper: np.ndarray | None = None
    split_dim: int | None = None
    split_val: float | None = None
    left: "Node | None" = None
    right: "Node | None" = None

    @property
    def is_leaf(self) -> bool:
        return self.split_dim is None

    def max_height(self, eta: int) -> int:
        """Maximum bin height b_h = eta * 2**k before a split is due."""
        return eta * (2 ** self.depth)


class _OnlineITree:
    """A single Online-iTree: a d-dimensional multi-resolution histogram."""

    def __init__(self, eta: int, depth_limit: float, rng: np.random.Generator):
        self.eta = eta
        self.depth_limit = depth_limit
        self.rng = rng
        self.root = Node(depth=0)

    # ------------------------------------------------------------------
    # Learning procedure (Algorithm 2)
    # ------------------------------------------------------------------
    def learn_point(self, x: np.ndarray) -> None:
        self._learn(x, self.root)

    def _learn(self, x: np.ndarray, node: Node) -> None:
        # Update bin height h and support R of every node along the path.
        node.height += 1
        if node.lower is None:
            node.lower = x.copy()
            node.upper = x.copy()
        else:
            np.minimum(node.lower, x, out=node.lower)
            np.maximum(node.upper, x, out=node.upper)

        if node.is_leaf:
            if (
                node.height >= node.max_height(self.eta)
                and node.depth < self.depth_limit
            ):
                self._split(node)
        else:
            if x[node.split_dim] < node.split_val:
                self._learn(x, node.left)
            else:
                self._learn(x, node.right)

    def _split(self, node: Node) -> None:
        """Split a full leaf bin in two (Figure 2 of the paper).

        A dimension q and split value p are sampled uniformly at random,
        then b_h synthetic points are sampled uniformly from the support R
        and used to initialize the heights and supports of the children.
        """
        d = node.lower.shape[0]
        q = int(self.rng.integers(0, d))
        lq, rq = float(node.lower[q]), float(node.upper[q])
        p = float(self.rng.uniform(lq, rq)) if rq > lq else lq

        b_h = node.height  # == eta * 2**k at split time
        X = self.rng.uniform(node.lower, node.upper, size=(b_h, d))
        mask_left = X[:, q] < p
        X_left, X_right = X[mask_left], X[~mask_left]

        node.split_dim = q
        node.split_val = p
        node.left = self._init_child(node.depth + 1, X_left)
        node.right = self._init_child(node.depth + 1, X_right)

    @staticmethod
    def _init_child(depth: int, X: np.ndarray) -> Node:
        child = Node(depth=depth, height=int(X.shape[0]))
        if X.shape[0] > 0:
            child.lower = X.min(axis=0)
            child.upper = X.max(axis=0)
        return child

    # ------------------------------------------------------------------
    # Forgetting procedure (Algorithm 3)
    # ------------------------------------------------------------------
    def forget_point(self, x: np.ndarray) -> None:
        self._forget(x, self.root)

    def _forget(self, x: np.ndarray, node: Node) -> None:
        # Decrease bin height h of every node along the path.
        node.height -= 1
        if not node.is_leaf:
            if node.height < node.max_height(self.eta):
                self._merge(node)
            else:
                if x[node.split_dim] < node.split_val:
                    self._forget(x, node.left)
                else:
                    self._forget(x, node.right)

    @staticmethod
    def _merge(node: Node) -> None:
        """Forget a split: merge child bins back into their parent
        (Figure 3 of the paper). The support R becomes the minimal
        hyperrectangle enclosing the children's supports."""
        supports = [
            (c.lower, c.upper)
            for c in (node.left, node.right)
            if c is not None and c.lower is not None
        ]
        if supports:
            node.lower = np.min([s[0] for s in supports], axis=0)
            node.upper = np.max([s[1] for s in supports], axis=0)
        node.split_dim = None
        node.split_val = None
        node.left = None
        node.right = None

    # ------------------------------------------------------------------
    # Scoring (Algorithm 4)
    # ------------------------------------------------------------------
    def point_depth(self, x: np.ndarray) -> float:
        node = self.root
        while not node.is_leaf:
            node = node.left if x[node.split_dim] < node.split_val else node.right
        return node.depth + _c(node.height, self.eta)


class ReferenceOnlineIForest:
    """Online Isolation Forest (reference implementation, Algorithm 1).

    Parameters
    ----------
    num_trees : int, default 32
        Ensemble size tau.
    window_size : int, default 2048
        Sliding window size omega.
    max_leaf_samples : int, default 32
        Split threshold parameter eta.
    seed : int | None
        Seed for reproducibility. Each tree gets an independent child RNG.

    Notes
    -----
    ``learn_score_one`` follows the per-point loop of Algorithm 1 exactly:
    learn the new point in every tree, forget the oldest point if the
    window overflows, then score the new point.
    """

    def __init__(
        self,
        num_trees: int = 32,
        window_size: int = 2048,
        max_leaf_samples: int = 32,
        seed: int | None = None,
    ):
        if window_size < max_leaf_samples:
            raise ValueError("window_size must be >= max_leaf_samples")
        self.num_trees = num_trees
        self.window_size = window_size
        self.max_leaf_samples = max_leaf_samples
        self.depth_limit = math.log2(window_size / max_leaf_samples)
        self._score_norm = max(self.depth_limit, 1e-12)  # c(omega, eta)

        root_rng = np.random.default_rng(seed)
        self.trees = [
            _OnlineITree(max_leaf_samples, self.depth_limit, np.random.default_rng(s))
            for s in root_rng.integers(0, 2**63 - 1, size=num_trees)
        ]
        self.window: deque[np.ndarray] = deque()

    # ------------------------------------------------------------------
    def learn_score_one(self, x: np.ndarray) -> float:
        """Process one stream point: learn, (maybe) forget, score."""
        x = np.asarray(x, dtype=np.float64)
        self.window.append(x)
        for tree in self.trees:
            tree.learn_point(x)
        if len(self.window) > self.window_size:
            oldest = self.window.popleft()
            for tree in self.trees:
                tree.forget_point(oldest)
        mean_depth = sum(t.point_depth(x) for t in self.trees) / self.num_trees
        return 2.0 ** (-mean_depth / self._score_norm)

    def learn_score_batch(self, X: np.ndarray) -> np.ndarray:
        """Process a chunk of points one at a time (paper streams in
        batches of 100 but preserves per-point semantics)."""
        X = np.asarray(X, dtype=np.float64)
        return np.array([self.learn_score_one(x) for x in X])

    # ------------------------------------------------------------------
    # Introspection (shared API with FastOnlineIForest; used by tests)
    # ------------------------------------------------------------------
    @property
    def window_occupancy(self) -> int:
        return len(self.window)

    def tree_roots(self) -> list[Node]:
        return [t.root for t in self.trees]
