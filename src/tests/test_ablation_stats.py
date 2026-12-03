"""Tes untuk ablation_stats."""
import numpy as np
import pandas as pd

from geoelectric_ml import ablation_stats as ab


def _toy(n=12):
    rng = np.random.default_rng(0)
    rows = []
    for s in range(n):
        for a in ("A", "B"):
            base = 0.5 + 0.01 * rng.standard_normal()
            rows.append({"seed": s, "variant": "baseline", "algorithm": a, "f1_macro": base,
                         "recall_X": 0.4, "recall_Y": 0.6})
            rows.append({"seed": s, "variant": "no_deep", "algorithm": a,
                         "f1_macro": base + 0.1 + 0.005 * rng.standard_normal(),
                         "recall_X": 0.7, "recall_Y": 0.8})
    return pd.DataFrame(rows)


def test_summary_shape_and_mean():
    t = ab.summarize_by_variant(_toy(), "f1_macro")
    assert len(t) == 4 and (t["n"] == 12).all()
    assert (t["ci_low"] < t["mean"]).all() and (t["mean"] < t["ci_high"]).all()


def test_paired_vs_baseline_detects_gain():
    t = ab.paired_vs_baseline(_toy(), "f1_macro", n_boot=500)
    assert set(t["variant"]) == {"no_deep"}
    assert (t["mean_diff"] > 0.08).all() and (t["ci_low"] > 0).all()
    assert (t["wins"] == 12).all() and (t["p_holm"] < 0.05).all()


def test_recall_and_rank_tables():
    df = _toy()
    r = ab.mean_recall_table(df, ["X", "Y"])
    assert np.isclose(r.loc["no_deep", "X"], 0.7)
    k = ab.rank_stability(df)
    assert k.shape == (2, 2) and np.allclose(k.sum(), 3.0)


def test_pool_algorithms_gives_one_row_per_seed_variant():
    df = _toy()
    pooled = ab.pool_algorithms(df, ["f1_macro"])
    assert len(pooled) == 12 * 2 and (pooled["algorithm"] == "Mean of algorithms").all()
    t = ab.paired_vs_baseline(pooled, "f1_macro", n_boot=300)
    assert len(t) == 1 and t.loc[0, "mean_diff"] > 0.08 and t.loc[0, "n"] == 12


def test_pooled_contrast_and_did_by_noise():
    rng = np.random.default_rng(1)
    rows = []
    for lvl, gain in ((0, 0.20), (20, 0.05)):
        for s in range(15):
            for a in ("A", "B"):
                base = 0.5 + 0.01 * rng.standard_normal()
                rows.append({"seed": s, "variant": "baseline", "noise": lvl, "algorithm": a, "f1_macro": base})
                rows.append({"seed": s, "variant": "no_deep", "noise": lvl, "algorithm": a,
                             "f1_macro": base + gain + 0.005 * rng.standard_normal()})
    df = pd.DataFrame(rows)
    t = ab.pooled_contrast_by_noise(df, ["f1_macro"], [("no_deep", "baseline")], n_boot=500)
    assert set(t["noise"]) == {0, 20} and (t["wins"] == 15).all()
    d = ab.did_across_noise(df, "f1_macro", "no_deep", "baseline", 20, 0, n_boot=500)
    assert d["effect_b"] > d["effect_a"] > 0 and d["ci_high"] < 0
