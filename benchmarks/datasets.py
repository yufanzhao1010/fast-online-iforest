"""Benchmark datasets from the Online-iForest paper (Leveni et al., ICML
2024, Table 2).

Nine datasets are fetched from the ADBench mirrors (Han et al., NeurIPS
2022; raw .npz files on GitHub), NYC Taxi is shingled from the Numenta
Anomaly Benchmark CSV, and Mulcross is generated (it is synthetic by
construction). Every loader returns ``(X, y)`` with ``y`` in {0, 1},
1 = anomaly. Files are cached under benchmarks/_data_cache/.

Not included: INSECTS (non-stationary; distributed from the USP DAMI page,
which requires a manual download — drop INSECTS.npz with keys X, y into
the cache directory to enable it).

Notes on fidelity:
- ADBench versions match the ODDS versions used in the paper for
  cardinality and dimensionality (e.g. http 567498x3, fraud 284807x29).
- Mulcross: the original FORTRAN generator (Rocke & Woodruff) is
  approximated with the standard parameterization: 10% anomalies in two
  dense clusters offset +-2 from the inlier Gaussian, n=262144, d=4.
- NYC Taxi Shingle: ridership series shingled with width 48 (one day of
  half-hour readings), 10273 shingles; a shingle is labeled anomalous if
  its last timestamp falls inside a NAB ground-truth anomaly window.
"""

from __future__ import annotations

import io
import json
import os
import urllib.request

import numpy as np

CACHE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "_data_cache")

_ADBENCH_URL = ("https://raw.githubusercontent.com/Minqi824/ADBench/main/"
                "adbench/datasets/Classical/{}.npz")
_ADBENCH_FILES = {
    "annthyroid": "2_annthyroid",
    "forestcover": "10_cover",
    "donors": "11_donors",
    "fraud": "13_fraud",
    "http": "16_http",
    "mammography": "23_mammography",
    "satellite": "30_satellite",
    "shuttle": "32_shuttle",
    "smtp": "34_smtp",
}
_NAB_DATA = ("https://raw.githubusercontent.com/numenta/NAB/master/"
             "data/realKnownCause/nyc_taxi.csv")
_NAB_WINDOWS = ("https://raw.githubusercontent.com/numenta/NAB/master/"
                "labels/combined_windows.json")


def _fetch(url: str, fname: str) -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, fname)
    if not os.path.exists(path):
        print(f"  downloading {fname} ...")
        with urllib.request.urlopen(url, timeout=120) as r:
            data = r.read()
        with open(path, "wb") as f:
            f.write(data)
    return path


def _load_adbench(name: str):
    path = _fetch(_ADBENCH_URL.format(_ADBENCH_FILES[name]), f"{name}.npz")
    with np.load(path, allow_pickle=False) as z:
        X = np.asarray(z["X"], dtype=np.float64)
        y = np.asarray(z["y"], dtype=np.int64).ravel()
    return X, y


def load_mulcross(seed: int = 0):
    rng = np.random.default_rng(seed)
    n, d = 262144, 4
    n_anom = n // 10
    n_in = n - n_anom
    X_in = rng.normal(0.0, 1.0, size=(n_in, d))
    half = n_anom // 2
    X_a1 = rng.normal(2.0, 0.5, size=(half, d))
    X_a2 = rng.normal(-2.0, 0.5, size=(n_anom - half, d))
    X = np.vstack([X_in, X_a1, X_a2])
    y = np.r_[np.zeros(n_in, dtype=np.int64), np.ones(n_anom, dtype=np.int64)]
    return X, y


def load_nyc_taxi_shingle(width: int = 48):
    data_path = _fetch(_NAB_DATA, "nyc_taxi.csv")
    win_path = _fetch(_NAB_WINDOWS, "nab_windows.json")
    rows = np.genfromtxt(data_path, delimiter=",", skip_header=1,
                         dtype=None, encoding="utf-8")
    stamps = np.array([r[0] for r in rows], dtype="datetime64[s]")
    values = np.array([r[1] for r in rows], dtype=np.float64)
    with open(win_path) as f:
        windows = json.load(f)["realKnownCause/nyc_taxi.csv"]
    bounds = [(np.datetime64(a.split(".")[0]), np.datetime64(b.split(".")[0]))
              for a, b in windows]
    n = len(values) - width + 1
    X = np.lib.stride_tricks.sliding_window_view(values, width).copy()
    last = stamps[width - 1:]
    y = np.zeros(n, dtype=np.int64)
    for a, b in bounds:
        y |= (last >= a) & (last <= b)
    return X, y


REGISTRY = {
    **{name: (lambda nm=name: _load_adbench(nm)) for nm in ()
       for name in ()},  # populated below for clarity
}
REGISTRY = {name: (lambda nm=name: _load_adbench(nm))
            for name in _ADBENCH_FILES}
REGISTRY["mulcross"] = load_mulcross
REGISTRY["nyc_taxi_shingle"] = load_nyc_taxi_shingle

#: datasets in the paper's Table 2, largest to smallest
PAPER_ORDER = ["donors", "http", "forestcover", "fraud", "mulcross", "smtp",
               "shuttle", "nyc_taxi_shingle", "mammography", "annthyroid",
               "satellite"]


def load(name: str):
    X, y = REGISTRY[name]()
    return X, y
