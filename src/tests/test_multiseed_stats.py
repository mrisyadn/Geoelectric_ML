"""Unit test untuk `geoelectric_ml.multiseed_stats` dan `multiseed` (kasus kecil/analitik)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geoelectric_ml import multiseed_stats as st  # noqa: E402


def _toy_matrix(n: int = 30, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = rng.normal(0.5, 0.01, size=n)
    return pd.DataFrame({"A": base + 0.03, "B": base + 0.01, "C": base + rng.normal(0, 1e-4, n)})


def test_holm_matches_manual():
    adj = st.holm_adjust(np.array([0.01, 0.04, 0.03]))
    # urut: 0.01*3=0.03; 0.03*2=0.06; 0.04*1=0.04 -> max kumulatif => 0.06
    np.testing.assert_allclose(adj, [0.03, 0.06, 0.06])


def test_friedman_detects_clear_difference():
    res = st.friedman_with_ranks(_toy_matrix())
    assert res["p_value"] < 1e-6
    assert list(res["avg_ranks"].index)[0] == "A"
    assert res["n_blocks"] == 30 and res["k"] == 3


def test_friedman_no_difference():
    rng = np.random.default_rng(1)
    m = pd.DataFrame(rng.normal(size=(30, 4)), columns=list("ABCD"))
    assert st.friedman_with_ranks(m)["p_value"] > 0.01


def test_nemenyi_cd_known_value():
    # Demsar (2006), Tabel 5: q_0.05 untuk k=6 adalah 2,850 -> CD = 2,850*sqrt(6*7/(6n))
    cd = st.nemenyi_critical_difference(6, 14)
    assert cd == pytest.approx(2.850 * np.sqrt(6 * 7 / (6 * 14)), rel=0.01)


def test_pairwise_wilcoxon_flags_only_real_gap():
    out = st.pairwise_wilcoxon_holm(_toy_matrix())
    sig = {(r.algo_a, r.algo_b): r.significant for r in out.itertuples()}
    assert sig[("A", "B")] and sig[("A", "C")]


def test_bootstrap_ci_contains_true_diff():
    rng = np.random.default_rng(3)
    a = rng.normal(0.52, 0.01, 200)
    b = a - 0.02 + rng.normal(0, 0.002, 200)
    m, lo, hi = st.bootstrap_paired_diff(a, b)
    assert lo < 0.02 < hi and m == pytest.approx(0.02, abs=0.002)


def test_mean_ci_table_and_monotonicity():
    rows = []
    for s in range(10):
        for algo in ("X", "Y"):
            for lvl, f in zip((0, 5, 10, 20), (0.5, 0.48, 0.46, 0.40)):
                rows.append({"seed": s, "noise": lvl, "algorithm": algo, "f1_macro": f + 0.001 * s})
    df = pd.DataFrame(rows)
    t = st.mean_ci_table(df)
    assert (t["n"] == 10).all() and (t["ci_low"] < t["mean"]).all()
    mono = st.stepwise_monotonicity(df)
    assert (mono["fully_monotone"] == 1.0).all()


def test_win_frequency_sums_to_one():
    w = st.win_frequency(_toy_matrix())
    assert w.sum() == pytest.approx(1.0) and w.index[0] == "A"
