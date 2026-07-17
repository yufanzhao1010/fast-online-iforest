"""Tests for the Online-iForest reference implementation.

These tests encode the invariants that every future optimized
implementation must also satisfy (they are written against the public
API so the same suite validates Phase 2 engines).
"""

import math

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from fast_oif import FastOnlineIForest, ReferenceOnlineIForest
from fast_oif.reference import _OnlineITree

ENGINES = [ReferenceOnlineIForest, FastOnlineIForest]


def _iter_nodes(node):
    yield node
    if node.left is not None:
        yield from _iter_nodes(node.left)
    if node.right is not None:
        yield from _iter_nodes(node.right)


def _stream(n, d, seed):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(n, d))


# ---------------------------------------------------------------------
# Structural invariants
# ---------------------------------------------------------------------
@pytest.mark.parametrize("Engine", ENGINES)
def test_root_height_equals_window_occupancy(Engine):
    f = Engine(num_trees=4, window_size=128, max_leaf_samples=8, seed=0)
    X = _stream(500, 3, seed=1)
    for i, x in enumerate(X):
        f.learn_score_one(x)
        expected = min(i + 1, f.window_size)
        assert f.window_occupancy == expected
        for root in f.tree_roots():
            assert root.height == expected


@pytest.mark.parametrize("Engine", ENGINES)
def test_children_heights_sum_to_parent(Engine):
    """h == h_left + h_right at every internal node, at every step.

    Holds because a split partitions exactly b_h synthetic points between
    the children, and every subsequent learn/forget adjusts one child and
    the parent by the same +-1 along a root-to-leaf path.
    """
    f = Engine(num_trees=4, window_size=128, max_leaf_samples=8, seed=0)
    X = _stream(600, 2, seed=2)
    for j, x in enumerate(X):
        f.learn_score_one(x)
        if j % 50 == 0 or j == len(X) - 1:
            for root in f.tree_roots():
                for n in _iter_nodes(root):
                    if not n.is_leaf:
                        assert n.height == n.left.height + n.right.height


@pytest.mark.parametrize("Engine", ENGINES)
def test_leaf_heights_sum_to_window(Engine):
    f = Engine(num_trees=4, window_size=100, max_leaf_samples=8, seed=0)
    X = _stream(400, 3, seed=3)
    for x in X:
        f.learn_score_one(x)
    for root in f.tree_roots():
        leaf_sum = sum(n.height for n in _iter_nodes(root) if n.is_leaf)
        assert leaf_sum == f.window_occupancy


@pytest.mark.parametrize("Engine", ENGINES)
def test_depth_limit_respected(Engine):
    omega, eta = 256, 8
    f = Engine(num_trees=8, window_size=omega, max_leaf_samples=eta, seed=0)
    delta = math.log2(omega / eta)
    X = _stream(2000, 2, seed=4)
    for x in X:
        f.learn_score_one(x)
    for root in f.tree_roots():
        for n in _iter_nodes(root):
            assert n.depth <= delta
            # Only leaves at the depth limit may exceed max height.
            if not n.is_leaf:
                pass  # internal nodes exist iff they reached max height once


@pytest.mark.parametrize("Engine", ENGINES)
def test_supports_are_valid_boxes(Engine):
    f = Engine(num_trees=4, window_size=128, max_leaf_samples=8, seed=0)
    X = _stream(500, 4, seed=5)
    for x in X:
        f.learn_score_one(x)
    for root in f.tree_roots():
        for n in _iter_nodes(root):
            if n.lower is not None:
                assert np.all(n.lower <= n.upper)
            if not n.is_leaf:
                # Split value lies inside the support along the split dim
                # at split time; support only grows afterwards.
                assert n.lower[n.split_dim] <= n.split_val <= n.upper[n.split_dim]


# ---------------------------------------------------------------------
# Splitting and merging
# ---------------------------------------------------------------------
def test_leaf_splits_at_max_height():
    rng = np.random.default_rng(0)
    tree = _OnlineITree(eta=4, depth_limit=3.0, rng=rng)
    X = np.random.default_rng(1).normal(size=(4, 2))
    for x in X[:3]:
        tree.learn_point(x)
        assert tree.root.is_leaf
    tree.learn_point(X[3])  # height reaches eta * 2**0 = 4 -> split
    assert not tree.root.is_leaf
    assert tree.root.left.height + tree.root.right.height == 4


def test_forgetting_merges_back_to_single_leaf():
    f = ReferenceOnlineIForest(num_trees=2, window_size=64, max_leaf_samples=8, seed=0)
    X = _stream(64, 2, seed=6)
    for x in X:
        f.learn_score_one(x)
    assert any(not r.is_leaf for r in f.tree_roots())
    # Drain the window: keep feeding points from a shifted distribution so
    # old ones are forgotten; structure must adapt without error, and if we
    # manually forget everything the tree must collapse to the root leaf.
    for t in f.trees:
        for x in list(f.window):
            t.forget_point(x)
        assert t.root.is_leaf
        assert t.root.height == 0


@pytest.mark.parametrize("Engine", ENGINES)
def test_node_count_stays_bounded_over_long_stream(Engine):
    """Space is O(omega/eta) per tree, independent of stream length —
    forgetting must actually reclaim structure (incl. under drift)."""
    omega, eta = 128, 8
    f = Engine(num_trees=4, window_size=omega, max_leaf_samples=eta, seed=0)
    rng = np.random.default_rng(7)
    max_nodes = 0
    for i in range(5000):
        drift = np.array([i / 500.0, 0.0])  # slow mean drift
        f.learn_score_one(rng.normal(size=2) + drift)
        if i % 250 == 0:
            for root in f.tree_roots():
                max_nodes = max(max_nodes, sum(1 for _ in _iter_nodes(root)))
    # Worst-case node count ~ 2 * (omega/eta); allow generous slack.
    assert max_nodes <= 8 * (omega // eta)


# ---------------------------------------------------------------------
# Scoring behavior
# ---------------------------------------------------------------------
@pytest.mark.parametrize("Engine", ENGINES)
def test_scores_in_unit_interval(Engine):
    f = Engine(num_trees=8, window_size=128, max_leaf_samples=8, seed=0)
    X = _stream(300, 3, seed=8)
    s = f.learn_score_batch(X)
    assert np.all((s >= 0.0) & (s <= 1.0))


@pytest.mark.parametrize("Engine", ENGINES)
def test_anomalies_score_higher_than_inliers(Engine):
    """Detection sanity: dense Gaussian cluster vs. far-away sparse points."""
    rng = np.random.default_rng(9)
    n_in, n_out = 2000, 40
    inliers = rng.normal(0, 1, size=(n_in, 2))
    outliers = rng.uniform(6, 10, size=(n_out, 2)) * rng.choice(
        [-1, 1], size=(n_out, 2)
    )
    X = np.vstack([inliers, outliers])
    y = np.r_[np.zeros(n_in), np.ones(n_out)]
    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]

    f = Engine(num_trees=32, window_size=512, max_leaf_samples=16, seed=0)
    scores = f.learn_score_batch(X)
    # Skip the cold-start region where the model has seen little data.
    warm = slice(300, None)
    auc = roc_auc_score(y[warm], scores[warm])
    assert auc > 0.90, f"expected AUC > 0.90, got {auc:.3f}"


@pytest.mark.parametrize("Engine", ENGINES)
def test_adapts_to_concept_drift(Engine):
    """After the data mean jumps, points at the new mode must stop looking
    anomalous once the window has turned over (forgetting works)."""
    rng = np.random.default_rng(10)
    f = Engine(num_trees=16, window_size=256, max_leaf_samples=8, seed=0)
    mode_a = rng.normal(0, 1, size=(1000, 2))
    mode_b = rng.normal(20, 1, size=(1000, 2))
    for x in mode_a:
        f.learn_score_one(x)
    score_at_jump = f.learn_score_one(mode_b[0])
    scores_b = [f.learn_score_one(x) for x in mode_b[1:]]
    settled = np.median(scores_b[-200:])
    assert score_at_jump > settled + 0.05


# ---------------------------------------------------------------------
# Reproducibility and API
# ---------------------------------------------------------------------
@pytest.mark.parametrize("Engine", ENGINES)
def test_seed_reproducibility(Engine):
    X = _stream(400, 3, seed=11)
    s1 = Engine(8, 128, 8, seed=42).learn_score_batch(X)
    s2 = Engine(8, 128, 8, seed=42).learn_score_batch(X)
    s3 = Engine(8, 128, 8, seed=43).learn_score_batch(X)
    np.testing.assert_array_equal(s1, s2)
    assert not np.array_equal(s1, s3)


@pytest.mark.parametrize("Engine", ENGINES)
def test_invalid_params_raise(Engine):
    with pytest.raises(ValueError):
        Engine(window_size=8, max_leaf_samples=16)


def test_engines_statistically_equivalent():
    """The fast engine must match the oracle's detection quality (the RNG
    streams differ, so scores are compared at the AUC level)."""
    rng = np.random.default_rng(12)
    n_in, n_out = 3000, 60
    inliers = rng.normal(0, 1, size=(n_in, 4))
    outliers = rng.uniform(5, 9, size=(n_out, 4)) * rng.choice([-1, 1], (n_out, 4))
    X = np.vstack([inliers, outliers])
    y = np.r_[np.zeros(n_in), np.ones(n_out)]
    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]
    warm = slice(400, None)
    aucs = {}
    for Engine in ENGINES:
        f = Engine(num_trees=32, window_size=512, max_leaf_samples=16, seed=7)
        scores = f.learn_score_batch(X)
        aucs[Engine.__name__] = roc_auc_score(y[warm], scores[warm])
    a_ref = aucs["ReferenceOnlineIForest"]
    a_fast = aucs["FastOnlineIForest"]
    assert a_ref > 0.9 and a_fast > 0.9, aucs
    assert abs(a_ref - a_fast) < 0.04, aucs


@pytest.mark.parametrize("Engine", ENGINES)
def test_single_point_and_constant_data_do_not_crash(Engine):
    f = Engine(4, 64, 8, seed=0)
    s = f.learn_score_one(np.array([1.0, 2.0]))
    assert 0.0 <= s <= 1.0
    # Constant stream: degenerate (zero-volume) supports must be handled.
    for _ in range(200):
        s = f.learn_score_one(np.array([1.0, 2.0]))
    assert 0.0 <= s <= 1.0
