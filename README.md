# fast-oif — Fast Online Isolation Forest

A high-performance implementation of **Online Isolation Forest** (Leveni,
Weigert Cassales, Pfahringer, Bifet, Boracchi — *ICML 2024*,
[PMLR 235:27288–27298](https://proceedings.mlr.press/v235/leveni24a.html),
[arXiv:2505.09593](https://arxiv.org/abs/2505.09593)), the streaming anomaly
detector based on ensembles of multi-resolution histogram trees with
learn/forget updates over a sliding window.

**This project keeps the published algorithm's semantics intact** and attacks
its computational cost through engineering: structure-of-arrays trees,
compiled traversal kernels, a fused learn+score walk, vectorized split
initialization, chunked stream processing, and tree-level parallelism.
The authors' [official implementation](https://github.com/ineveLoppiliF/Online-Isolation-Forest)
is the baseline for both correctness (paired ROC AUC over seeded runs) and
speed. See [DESIGN.md](DESIGN.md) for the full plan and rationale.

## Status

- [x] **Phase 1 — Baseline & oracle.** Faithful reference implementation from
      the paper's pseudocode (`fast_oif.reference`), invariant-based test
      suite (23 tests), and baseline profiling.
- [x] **Phase 2 — Core engine.** Flat-array trees + Numba-compiled kernels,
      fused learn+score traversal (with exact dirty-rescore after forgets),
      allocation-free splits/merges via node pools, chunked stream driver.
      **23.5x single-thread speedup** over the reference at identical AUC.
- [x] **Phase 3 — Throughput.** Tree-parallel chunk driver (`prange` over
      the independent trees; scores bit-identical for any thread count via
      per-tree RNG streams and fixed-order reduction). The restructure alone
      lifted single-thread throughput to **~85-100k pts/sec (35.7x)**;
      measure multi-core scaling on your machine with
      `python benchmarks/scaling.py`.
- [x] **Phase 4 — Real-data benchmark harness.** Loaders for 11 of the
      paper's datasets (ADBench mirrors + NAB taxi shingling + Mulcross
      generator) and a CLI reproducing the paper's protocol
      (`benchmarks/run_benchmark.py`). Preview results below; the full
      30-run comparison incl. the authors' implementation is a
      one-command run on real hardware.

### Where the time goes (baseline profile)

Reference implementation, synthetic stream (20k points, d=8) with the
paper's defaults (τ=32, ω=2048, η=32): **~3.2k points/sec**, split roughly
**72% learn / 18% forget / 10% score**. The dominant cost is Python-level
recursive tree traversal (11.3M `is_leaf` calls alone), not the split
procedure — exactly the profile that flat arrays + compiled kernels address.
Reproduce with `python benchmarks/profile_baseline.py`.

### Results so far (Phase 2)

Same planted-anomaly stream and parameters, single thread
(`python benchmarks/compare_speed.py`):

| engine            | throughput      | ROC AUC | speedup |
|-------------------|-----------------|---------|---------|
| reference (oracle)| ~2.3k pts/sec   | 1.0000  | 1x      |
| **fast (compiled)** | **~53k pts/sec** | 1.0000  | **23.5x** |

Throughput is flat in stream length and nearly flat in dimension. The
fast engine passes the same 27-test invariant suite as the oracle; scores
differ only through the RNG stream, and AUC equivalence is enforced by test.

### Real-data preview (paper's datasets, fast engine, 3 runs, 1 CPU core)

| dataset | n | d | ROC AUC | pts/sec |
|---|---|---|---|---|
| donors | 619,326 | 10 | 0.858 ± 0.026 | 82k |
| http | 567,498 | 3 | 0.994 ± 0.002 | 100k |
| forestcover | 286,048 | 10 | 0.799 ± 0.061 | 83k |
| fraud | 284,807 | 29 | 0.939 ± 0.012 | 63k |
| mulcross | 262,144 | 4 | 0.977 ± 0.001 | 99k |
| smtp | 95,156 | 3 | 0.887 ± 0.016 | 103k |
| shuttle | 49,097 | 9 | 0.984 ± 0.003 | 88k |
| mammography | 11,183 | 6 | 0.828 ± 0.010 | 104k |
| nyc_taxi_shingle | 10,273 | 48 | 0.561 ± 0.019 | 63k |
| annthyroid | 7,200 | 6 | 0.717 ± 0.033 | 103k |
| satellite | 6,435 | 36 | 0.642 ± 0.015 | 59k |

On the small datasets where the (slow) oracle was also run head-to-head,
AUCs agree within run-to-run variance (mammography matches to 4 decimals).
The taxi-shingle labels here are an NAB-window approximation (see
`benchmarks/datasets.py`), so that row is not directly comparable to the
paper. Reproduce everything with
`python benchmarks/run_benchmark.py --runs 30 --engines fast reference`.

## Quickstart

```bash
pip install -e ".[dev]"
pytest
```

```python
import numpy as np
from fast_oif import FastOnlineIForest

forest = FastOnlineIForest(num_trees=32, window_size=2048,
                           max_leaf_samples=32, seed=0)

for x in stream:                      # x: 1-D numpy array
    score = forest.learn_score_one(x) # anomaly score in [0, 1]
```

## Repository layout

```
src/fast_oif/reference.py   # slow, obviously-correct oracle (the paper, verbatim)
src/fast_oif/forest.py      # public API / optimized engine
tests/                      # invariants every engine must satisfy
benchmarks/                 # profiling + paper-benchmark reproduction
DESIGN.md                   # engineering design document
```

## Citation

If you use this code, please cite the original paper:

```bibtex
@inproceedings{leveni2024online,
  title     = {Online Isolation Forest},
  author    = {Leveni, Filippo and Weigert Cassales, Guilherme and
               Pfahringer, Bernhard and Bifet, Albert and Boracchi, Giacomo},
  booktitle = {Proceedings of the 41st International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {235},
  pages     = {27288--27298},
  year      = {2024}
}
```

## License

MIT. This is an independent reimplementation from the paper's published
pseudocode; it does not derive from the authors' source code.
