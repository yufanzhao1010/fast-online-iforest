# Fast Online Isolation Forest — Design Document

## 1. Goal

Significantly reduce the computational cost of **Online Isolation Forest (Online-iForest)**
[Leveni et al., ICML 2024] through implementation engineering, while preserving the algorithm's
semantics: identical anomaly-scoring behavior (statistically equivalent ROC AUC across seeds)
at a fraction of the wall-clock time and memory overhead.

This is an **engineering contribution, not an algorithmic one**. The algorithm — sliding-window
learn/forget over an ensemble of multi-resolution histogram trees — is kept exactly as published.
The reference point for both correctness and speed is the authors' official Python
implementation (github.com/ineveLoppiliF/Online-Isolation-Forest).

**Success criterion:** ≥10× single-thread speedup over the official implementation on the
paper's benchmark suite, with ROC AUC statistically indistinguishable from baseline
(paired comparison over 30 seeded runs), plus near-linear multi-core scaling across trees.

## 2. Background

Online-iForest (Leveni, Weigert Cassales, Pfahringer, Bifet, Boracchi; ICML 2024, PMLR 235)
is a streaming anomaly detector. Each of τ trees is a d-dimensional multi-resolution histogram.
Every node stores a bin height h (points that crossed it) and a support R (bounding
hyperrectangle). A sliding buffer W of the ω most recent points drives updates:

- **Learn(x_t):** traverse root→leaf, incrementing h and expanding R along the path; a leaf at
  depth k splits when h reaches η·2^k (random dimension q, random split value p, children
  initialized by sampling η·2^k synthetic points uniformly from R).
- **Forget(x_{t−ω}):** traverse root→leaf decrementing h; internal nodes whose h drops below
  η·2^k merge their children.
- **Score(x_t):** traverse root→leaf in every tree, average leaf depths, map to
  s_t = 2^(−E(D)/c(ω,η)).

Average time complexity is O(n·τ·log₂(ω/η)) — already the fastest online method in its
comparison set (asdIFOR, HST, RRCF, LODA). Our target is the large constant factor sitting
on top of that asymptotic bound in the reference implementation.

## 3. Where the time goes (profiling hypotheses)

To be confirmed empirically in Phase 1, but from reading the code and pseudocode:

1. **Python object/dispatch overhead.** Trees are graphs of Python node objects traversed
   recursively; every hop costs attribute lookups, function-call frames, and pointer chasing.
2. **Three traversals per point per tree.** learn(x_t), forget(x_{t−ω}), and score(x_t) each
   walk a root→leaf path — 3τ traversals per stream element. learn(x_t) and score(x_t) follow
   the *identical* path, so the depth can be captured during the learn walk at zero extra cost.
   (Output-identical → this is an implementation optimization, not an algorithm change.)
3. **Synthetic sampling at splits.** Each split draws η·2^k uniform points in R^d to initialize
   child heights/supports. We keep this step (it is part of the published algorithm) but
   vectorize it: one NumPy/compiled RNG call instead of a Python loop over points.
4. **Per-point Python-level loop.** The stream driver crosses the interpreter boundary for
   every (point × tree) pair.

## 4. Optimization plan

All variants preserve algorithm semantics. Each lever lands as a separate, benchmarked commit.

### 4.1 Array-based tree layout (structure-of-arrays)
Replace node objects with preallocated flat arrays indexed by node id:
`left[i]`, `right[i]`, `split_dim[i]`, `split_val[i]`, `height[i]`, `support_lo[i, :]`,
`support_hi[i, :]`, `depth[i]`. Node creation = grabbing an id from a free list; merging =
returning two ids. Benefits: cache locality, no GC pressure, no attribute-lookup cost, and the
whole structure becomes compilable.

### 4.2 Compiled hot path
Implement learn/forget/score as Numba `@njit` kernels over the flat arrays (fallback plan:
Cython or a small C++ core with pybind11 if Numba's compilation limits bite). The Python layer
becomes a thin scikit-learn-style API (`fit_score_partial`, `learn_batch`, `score_batch`).

### 4.3 Fused learn+score traversal
One walk per tree per point serves both the height/support update and the depth measurement.
Cuts traversals per point from 3τ to 2τ (~33% fewer), bit-identical outputs.

### 4.4 Vectorized split initialization
Draw the η·2^k uniform samples for child-bin initialization as a single vectorized RNG call;
partition counts and child supports via array reductions rather than per-point Python.

### 4.5 Batch stream processing
The paper itself feeds the stream in chunks of 100. Process a chunk through each tree inside
compiled code, amortizing the interpreter boundary to once per (chunk × tree) — with the
learn/forget interleaving order kept identical to per-point processing so semantics don't drift.

### 4.6 Tree-level parallelism
Trees are fully independent. Parallelize across τ trees (Numba `prange` / thread pool; trees
are compiled no-GIL kernels so threads scale). Report both single-thread and multi-core numbers
so the algorithmic-constant improvement and the parallelism win are separable.

### 4.7 Memory
Preallocate node pools sized by the worst-case node count O(τ·ω/η); ring buffer for W.
Zero steady-state allocation.

## 5. Evaluation

**Datasets:** the 11 stationary datasets from the paper (Donors, Http, ForestCover, Fraud,
Mulcross, Smtp, Shuttle, Mammography, NYC Taxi Shingle, Annthyroid, Satellite) plus the
INSECTS concept-drift dataset. Same protocol as the paper: τ=32, ω=2048, η=32, stream in
batches of 100, 30 shuffled runs per dataset.

**Metrics:**
- Effectiveness: ROC AUC per dataset (paired vs. baseline, same shuffles/seeds).
- Efficiency: total wall-clock time, throughput (points/sec), peak RSS.
- Scaling: throughput vs. number of threads; time vs. stream length (linearity check).

**Correctness gates:**
- Unit tests for learn/forget/score against a slow, obviously-correct reference implementation.
- Property tests: sum of leaf heights equals window occupancy; supports always enclose data;
  merge inverts split bookkeeping.
- AUC equivalence: per-dataset paired analysis over 30 runs; report critical-difference
  diagrams mirroring the paper's methodology (Nemenyi post-hoc, Autorank).

**Ablation:** cumulative speedup ladder — baseline → +arrays → +compiled → +fused traversal
→ +vectorized splits → +batching → +threads — so readers can see what each lever bought.

## 6. Repository layout (public GitHub)

```
fast-online-iforest/
├── README.md              # what/why, headline speedup chart, quickstart
├── DESIGN.md              # this document
├── LICENSE                # MIT
├── pyproject.toml         # pip-installable package
├── src/fast_oif/
│   ├── forest.py          # public API (partial_fit / score_partial)
│   ├── _kernels.py        # Numba-compiled learn/forget/score
│   └── reference.py       # slow reference implementation (correctness oracle)
├── tests/                 # unit + property tests
├── benchmarks/
│   ├── datasets.py        # download/prepare the 12 benchmark datasets
│   ├── run_benchmark.py   # reproduces all tables/figures
│   └── profile_baseline.py
└── results/               # CSVs + generated figures
```

**Licensing note:** the official Online-iForest repository has no visible LICENSE file, so we
reimplement from the paper's pseudocode rather than deriving from their code. Their
implementation is invoked only as an external benchmark subject. Our code ships under MIT.

## 7. Phases

1. **Baseline & profiling** — reproduce paper numbers with the official implementation;
   cProfile/py-spy flame graphs to confirm §3 hypotheses; write the slow reference oracle
   and test suite.
2. **Core engine** — flat-array trees + compiled kernels + fused traversal (§4.1–4.3),
   validated against the oracle.
3. **Throughput work** — vectorized splits, batching, threading, memory pools (§4.4–4.7).
4. **Evaluation & release** — full benchmark, ablation ladder, plots, README, PyPI-ready
   packaging, GitHub publication.

## 8. References

- F. Leveni, G. Weigert Cassales, B. Pfahringer, A. Bifet, G. Boracchi. *Online Isolation
  Forest.* ICML 2024, PMLR 235:27288–27298. arXiv:2505.09593.
- F. T. Liu, K. M. Ting, Z.-H. Zhou. *Isolation Forest.* ICDM 2008.
- A. Saffari, C. Leistner, J. Santner, M. Godec, H. Bischof. *On-line Random Forests.*
  ICCV Workshops 2009. (Array/statistics-based online tree engineering;
  github.com/amirsaffari/online-random-forests, MIT.)
- H. Xu et al. *Simplest Streaming Trees.* arXiv:2110.08483. (Streaming-forest engineering
  practices: batch updates, joblib parallelism.)
