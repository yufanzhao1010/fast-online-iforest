"""Compiled kernels for the fast Online-iForest engine.

Trees live in preallocated structure-of-arrays storage (one row block per
tree, one column per node id); traversals are iterative Numba kernels.
Semantics match the reference implementation exactly (see reference.py),
modulo the RNG stream:

- Fused learn+score: learn(x_t) and score(x_t) walk the same root-to-leaf
  path, so the depth is recorded during the learn walk. Because Algorithm 1
  scores *after* forgetting, a tree's depth is re-measured only when its
  forget traversal could have changed the answer: it triggered a merge, or
  it ended in the same leaf x_t landed in (both rare). This keeps outputs
  identical to learn -> forget -> score while eliminating ~all score walks.
- Splits initialize children from b_h = eta * 2**k uniform synthetic samples
  drawn inside the parent support, exactly as published, but sample
  coordinates are consumed on the fly (counts + bounding boxes) with zero
  allocation.
- Merges reclaim whole subtrees into a per-tree free list; steady-state
  processing allocates nothing.

Node pool capacity: an internal node at depth k has height >= eta * 2**k,
and same-depth heights sum to at most omega + 1 (the transient occupancy
between learn and forget). Hence internal nodes I < 2 * (omega + 1) / eta
and total nodes 2I + 1 < 4 * (omega + 1) / eta + 1. The pool is sized above
this bound, so exhaustion is impossible; a guard flag exists regardless.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

# xorshift64* constants
_U12 = np.uint64(12)
_U25 = np.uint64(25)
_U27 = np.uint64(27)
_U11 = np.uint64(11)
_MULT = np.uint64(2685821657736338717)
_INV53 = 1.0 / 9007199254740992.0  # 2**-53


@njit(inline="always", cache=True)
def _rand_float(rng_state, t):
    """Uniform float64 in [0, 1) from tree t's xorshift64* stream."""
    s = rng_state[t]
    s ^= s >> _U12
    s ^= s << _U25
    s ^= s >> _U27
    rng_state[t] = s
    return ((s * _MULT) >> _U11) * _INV53


@njit(inline="always", cache=True)
def _rand_int(rng_state, t, n):
    r = int(_rand_float(rng_state, t) * n)
    if r >= n:
        r = n - 1
    return r


@njit(inline="always", cache=True)
def _c_adj(h, eta):
    """Unbuilt-subtree depth adjustment c(h, eta) = log2(h / eta), h > eta."""
    if h <= eta:
        return 0.0
    return np.log2(h / eta)


@njit(inline="always", cache=True)
def _alloc(free_stack, free_count, t):
    c = free_count[t] - 1
    free_count[t] = c
    return np.int64(free_stack[t, c])


@njit(inline="always", cache=True)
def _release(free_stack, free_count, t, node):
    c = free_count[t]
    free_stack[t, c] = node
    free_count[t] = c + 1


@njit(cache=True)
def _split(t, node, left, right, sdim, sval, hgt, dep, lo, hi, has_sup,
           free_stack, free_count, rng_state):
    """Split a full leaf bin (Figure 2): sample dimension q and value p,
    then initialize children from b_h synthetic points uniform in the
    support, consuming coordinates on the fly."""
    d = lo.shape[2]
    q = _rand_int(rng_state, t, d)
    lq = lo[t, node, q]
    rq = hi[t, node, q]
    if rq > lq:
        p = lq + (rq - lq) * _rand_float(rng_state, t)
    else:
        p = lq

    b = hgt[t, node]
    lc = _alloc(free_stack, free_count, t)
    rc = _alloc(free_stack, free_count, t)
    kd = dep[t, node] + 1

    for k in range(d):
        lo[t, lc, k] = np.inf
        hi[t, lc, k] = -np.inf
        lo[t, rc, k] = np.inf
        hi[t, rc, k] = -np.inf

    hl = 0
    for _ in range(b):
        xq = lq + (rq - lq) * _rand_float(rng_state, t)
        if xq < p:
            hl += 1
            c = lc
        else:
            c = rc
        if xq < lo[t, c, q]:
            lo[t, c, q] = xq
        if xq > hi[t, c, q]:
            hi[t, c, q] = xq
        for k in range(d):
            if k == q:
                continue
            a = lo[t, node, k]
            v = a + (hi[t, node, k] - a) * _rand_float(rng_state, t)
            if v < lo[t, c, k]:
                lo[t, c, k] = v
            if v > hi[t, c, k]:
                hi[t, c, k] = v

    hgt[t, lc] = hl
    hgt[t, rc] = b - hl
    dep[t, lc] = kd
    dep[t, rc] = kd
    left[t, lc] = -1
    right[t, lc] = -1
    sdim[t, lc] = -1
    left[t, rc] = -1
    right[t, rc] = -1
    sdim[t, rc] = -1
    has_sup[t, lc] = hl > 0
    has_sup[t, rc] = (b - hl) > 0

    left[t, node] = lc
    right[t, node] = rc
    sdim[t, node] = q
    sval[t, node] = p


@njit(cache=True)
def _learn_fused(t, x, left, right, sdim, sval, hgt, dep, lo, hi, has_sup,
                 free_stack, free_count, rng_state, eta, depth_limit,
                 overflow):
    """Learning traversal (Algorithm 2) that also returns the score depth
    of x, measured exactly as a post-learn score walk would."""
    d = x.shape[0]
    node = np.int64(0)
    while True:
        hgt[t, node] += 1
        if has_sup[t, node]:
            for k in range(d):
                v = x[k]
                if v < lo[t, node, k]:
                    lo[t, node, k] = v
                if v > hi[t, node, k]:
                    hi[t, node, k] = v
        else:
            for k in range(d):
                lo[t, node, k] = x[k]
                hi[t, node, k] = x[k]
            has_sup[t, node] = True

        if left[t, node] == -1:  # leaf
            kk = dep[t, node]
            if hgt[t, node] >= (eta << kk) and kk < depth_limit:
                if free_count[t] >= 2:
                    _split(t, node, left, right, sdim, sval, hgt, dep,
                           lo, hi, has_sup, free_stack, free_count,
                           rng_state)
                    if x[sdim[t, node]] < sval[t, node]:
                        child = np.int64(left[t, node])
                    else:
                        child = np.int64(right[t, node])
                    return dep[t, child] + _c_adj(hgt[t, child], eta), child
                overflow[0] = 1  # unreachable by the capacity bound
            return kk + _c_adj(hgt[t, node], eta), node

        if x[sdim[t, node]] < sval[t, node]:
            node = np.int64(left[t, node])
        else:
            node = np.int64(right[t, node])


@njit(cache=True)
def _merge(t, node, left, right, sdim, lo, hi, has_sup,
           free_stack, free_count, stack_buf):
    """Forget a split (Figure 3): support becomes the minimal box enclosing
    the children's supports; both child subtrees return to the free list."""
    lc = left[t, node]
    rc = right[t, node]
    d = lo.shape[2]
    if has_sup[t, lc] or has_sup[t, rc]:
        for k in range(d):
            a = np.inf
            b = -np.inf
            if has_sup[t, lc]:
                a = lo[t, lc, k]
                b = hi[t, lc, k]
            if has_sup[t, rc]:
                if lo[t, rc, k] < a:
                    a = lo[t, rc, k]
                if hi[t, rc, k] > b:
                    b = hi[t, rc, k]
            lo[t, node, k] = a
            hi[t, node, k] = b
        has_sup[t, node] = True

    top = 0
    stack_buf[top] = lc
    top += 1
    stack_buf[top] = rc
    top += 1
    while top > 0:
        top -= 1
        n2 = stack_buf[top]
        if left[t, n2] != -1:
            stack_buf[top] = left[t, n2]
            top += 1
            stack_buf[top] = right[t, n2]
            top += 1
        left[t, n2] = -1
        right[t, n2] = -1
        sdim[t, n2] = -1
        has_sup[t, n2] = False
        _release(free_stack, free_count, t, n2)

    left[t, node] = -1
    right[t, node] = -1
    sdim[t, node] = -1


@njit(cache=True)
def _forget(t, x, watch_leaf, left, right, sdim, sval, hgt, dep, lo, hi,
            has_sup, free_stack, free_count, eta, stack_buf):
    """Forgetting traversal (Algorithm 3). Returns True iff this traversal
    could have changed x_t's score in this tree (merge occurred, or the
    forgotten point shared x_t's leaf)."""
    node = np.int64(0)
    while True:
        hgt[t, node] -= 1
        if left[t, node] == -1:
            return node == watch_leaf
        if hgt[t, node] < (eta << dep[t, node]):
            _merge(t, node, left, right, sdim, lo, hi, has_sup,
                   free_stack, free_count, stack_buf)
            return True
        if x[sdim[t, node]] < sval[t, node]:
            node = np.int64(left[t, node])
        else:
            node = np.int64(right[t, node])


@njit(cache=True)
def _score(t, x, left, right, sdim, sval, hgt, dep, eta):
    """Scoring traversal (Algorithm 4)."""
    node = np.int64(0)
    while left[t, node] != -1:
        if x[sdim[t, node]] < sval[t, node]:
            node = np.int64(left[t, node])
        else:
            node = np.int64(right[t, node])
    return dep[t, node] + _c_adj(hgt[t, node], eta)


@njit(parallel=True, cache=True)
def process_chunk_trees(S, c0, omega, left, right, sdim, sval, hgt, dep,
                        lo, hi, has_sup, free_stack, free_count, rng_state,
                        eta, depth_limit, depth_arr, stack_bufs, overflow):
    """Stream a chunk through the forest, parallel over trees.

    S is the combined point sequence [current window (oldest first) ++ new
    chunk] and c0 the window occupancy, so tree t's work is fully
    self-contained: for the i-th new point (global index g = c0 + i) it
    learns S[g] (fused with scoring), and — because occupancy saturates at
    omega — forgets S[g - omega] iff g >= omega, re-scoring only when that
    forget was dirty. Per-tree RNG streams and free lists make trees
    embarrassingly parallel; depth_arr[t, i] receives the result.
    """
    T = left.shape[0]
    n = S.shape[0] - c0
    for t in prange(T):
        for i in range(n):
            g = c0 + i
            x = S[g]
            dpt, leaf = _learn_fused(
                t, x, left, right, sdim, sval, hgt, dep, lo, hi,
                has_sup, free_stack, free_count, rng_state, eta,
                depth_limit, overflow)
            if g >= omega:
                if _forget(t, S[g - omega], leaf, left, right, sdim, sval,
                           hgt, dep, lo, hi, has_sup, free_stack,
                           free_count, eta, stack_bufs[t]):
                    dpt = _score(t, x, left, right, sdim, sval, hgt, dep,
                                 eta)
            depth_arr[t, i] = dpt


@njit(cache=True)
def reduce_scores(depth_arr, norm, scores):
    """Deterministic (fixed-order) reduction of per-tree depths to anomaly
    scores, so results are identical for any thread count."""
    T, n = depth_arr.shape
    for i in range(n):
        s = 0.0
        for t in range(T):
            s += depth_arr[t, i]
        scores[i] = 2.0 ** (-(s / T) / norm)
