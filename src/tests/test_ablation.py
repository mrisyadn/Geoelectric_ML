"""Unit test `geoelectric_ml.ablation`: struktur varian, reproduksi baseline, laju salah."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from geoelectric_ml import ablation as ab  # noqa: E402
from geoelectric_ml import multiseed as ms  # noqa: E402


@pytest.mark.parametrize(
    "variant,n_layers", [("no_deep", 2), ("locked_deep", 3), ("random_deep_3", 3)]
)
def test_variant_structure(variant, n_layers):
    rng = np.random.default_rng(0)
    for name in ("Clay", "Andesite", "Granite"):
        m = ab.generate_ablation_model(rng, name, variant)
        assert m.n_layers == n_layers and len(m.thicknesses) == n_layers - 1
        assert m.layer_labels[1] == name  # target tetap di lapisan 2


def test_locked_deep_is_constant_and_random_deep_varies():
    rng = np.random.default_rng(1)
    locked = {ab.generate_ablation_model(rng, "Sand", "locked_deep").resistivities[2] for _ in range(20)}
    assert locked == {ab.LOCKED_DEEP_RHO} and ab.LOCKED_DEEP_RHO == pytest.approx(5000.0)
    rand = [ab.generate_ablation_model(rng, "Sand", "random_deep_3") for _ in range(50)]
    assert len({round(m.resistivities[2], 3) for m in rand}) > 40
    assert all(m.layer_labels[2].split(" (")[0] != "Sand" for m in rand)  # litologi lain, bukan target


def test_baseline_variant_reproduces_multiseed_baseline():
    a = ab.generate_variant_dataframe(7, "baseline", n_samples_per_class=5)
    b = ms.generate_baseline_dataframe(7, n_samples_per_class=5)
    np.testing.assert_allclose(a.drop(columns="Lithology").to_numpy(),
                               b.drop(columns="Lithology").to_numpy(), rtol=1e-12)
    assert (a["Lithology"] == b["Lithology"]).all()


def test_unknown_variant_raises():
    with pytest.raises(ValueError):
        ab.generate_ablation_model(np.random.default_rng(0), "Clay", "nope")


def test_confusion_rate_and_top_pair():
    classes = ["A", "B", "C"]
    cm = np.array([[6, 3, 1], [0, 10, 0], [2, 0, 8]])
    assert ab.confusion_rate(cm, classes, "A", "B") == pytest.approx(0.3)
    assert ab.top_confused_pair(cm, classes) == ("A", "B", 3)


def test_run_ablation_seed_small_smoke(monkeypatch):
    """Smoke test: pipeline lengkap pada dataset sangat kecil dan satu algoritma."""
    monkeypatch.setattr(ab, "generate_variant_dataframe", lambda seed, variant: _small(seed, variant))
    best = {("noise0", "DecisionTree"): {"max_depth": 5}}
    df = ab.run_ablation_seed(3, best, variants=("no_deep",), noise_levels=(0,), algorithms=("DecisionTree",))
    assert len(df) == 1 and 0.0 <= df.f1_macro.iloc[0] <= 1.0
    assert {"andesite_to_granite", "recall_Clay", "top_pair"} <= set(df.columns)


def _small(seed, variant):
    import numpy as _np
    from geoelectric_ml.config import DATASET_CONFIG, SURVEY_CONFIG
    from geoelectric_ml.dataset_builder import curves_to_dataframe
    from geoelectric_ml.forward_modelling import forward_model_schlumberger
    children = _np.random.SeedSequence(seed).spawn(len(DATASET_CONFIG.class_names))
    curves = []
    for name, child in zip(DATASET_CONFIG.class_names, children):
        rng = _np.random.default_rng(child)
        for _ in range(60):
            curves.append(forward_model_schlumberger(ab.generate_ablation_model(rng, name, variant), SURVEY_CONFIG))
    return curves_to_dataframe(curves)
