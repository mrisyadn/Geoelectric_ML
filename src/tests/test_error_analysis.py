"""Unit test `geoelectric_ml.error_analysis` pada kasus yang diketahui hasilnya."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geoelectric_ml import error_analysis as ea  # noqa: E402


def _df(a, b):
    return pd.DataFrame({"label": ["A"] * len(a) + ["B"] * len(b), "log_rho": np.r_[a, b]})


def test_ovl_identical_is_one_and_disjoint_is_zero():
    rng = np.random.default_rng(0)
    x = rng.normal(2.5, 0.3, 20000)
    same = ea.pairwise_overlap_coefficient(_df(x, x), ["A", "B"])
    assert same.ovl.iloc[0] == pytest.approx(1.0)
    assert same.bayes_pair_accuracy.iloc[0] == pytest.approx(0.5)
    disjoint = ea.pairwise_overlap_coefficient(_df(x - 2, x + 1), ["A", "B"])
    assert disjoint.ovl.iloc[0] == pytest.approx(0.0, abs=1e-9)
    assert disjoint.bayes_pair_accuracy.iloc[0] == pytest.approx(1.0)


def test_ovl_gaussian_known_value():
    # dua normal dengan beda rerata 2*sigma: OVL = 2*Phi(-1) ~= 0,3173
    rng = np.random.default_rng(1)
    a = rng.normal(2.0, 0.3, 200000); b = rng.normal(2.6, 0.3, 200000)
    ovl = ea.pairwise_overlap_coefficient(_df(a, b), ["A", "B"], bin_width=0.02).ovl.iloc[0]
    assert ovl == pytest.approx(0.3173, abs=0.01)


def test_rate_by_group():
    meta = pd.DataFrame({
        "y": ["X"] * 6, "pred": ["Y", "Y", "X", "X", "Y", "X"],
        "g": ["a", "a", "a", "b", "b", "b"],
    })
    out = ea.rate_by_group(meta, "X", "Y", "g").set_index("group")
    assert out.loc["a", "rate"] == pytest.approx(2 / 3)
    assert out.loc["b", "rate"] == pytest.approx(1 / 3)
    assert (out["n"] == 3).all()


def test_permutation_importance_finds_informative_feature():
    from sklearn.ensemble import RandomForestClassifier
    rng = np.random.default_rng(2)
    n = 600
    y = rng.integers(0, 2, n)
    X = pd.DataFrame({"f_signal": y + rng.normal(0, 0.3, n), "f_noise": rng.normal(size=n)})
    imp = ea.permutation_importance_by_subset(
        lambda: RandomForestClassifier(n_estimators=50, random_state=0), X, y,
        np.ones(n, dtype=bool), n_repeats=5,
    )
    assert imp.index[0] == "f_signal" and imp.iloc[0] > 0.1
