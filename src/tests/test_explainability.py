"""
test_explainability.py
========================

Unit test untuk modul `geoelectric_ml.explainability`.

Tujuan
------
Memvalidasi:
1. `compute_shap_values_tree_based` menghasilkan struktur output yang benar.
2. `compute_mean_abs_shap_per_feature` menghitung agregasi dengan benar
   (diverifikasi terhadap kasus sintetis yang diketahui hasilnya).
3. `rank_features_by_importance` mengurutkan dengan benar.
4. Properti aditivitas SHAP (sum of SHAP values + expected value = prediksi
   model) sebagai validasi fundamental bahwa implementasi SHAP benar.

Cara menjalankan:
    pytest src/tests/test_explainability.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geoelectric_ml.explainability import (
    compute_mean_abs_shap_per_feature,
    compute_shap_values_tree_based,
    rank_features_by_importance,
)


@pytest.fixture
def dummy_multiclass_data():
    rng = np.random.default_rng(42)
    n_per_class = 60
    class_centers = {0: [0, 0, 0, 0, 0], 1: [5, 0, 0, 0, 0], 2: [0, 5, 0, 0, 0]}

    X_list, y_list = [], []
    for cls, center in class_centers.items():
        X_list.append(rng.normal(center, 0.5, size=(n_per_class, 5)))
        y_list.append(np.full(n_per_class, cls))

    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    return X, y


@pytest.fixture
def trained_rf_model(dummy_multiclass_data):
    X, y = dummy_multiclass_data
    model = RandomForestClassifier(n_estimators=20, random_state=42)
    model.fit(X, y)
    return model


class TestComputeShapValuesTreeBased:
    def test_output_shape_correct(self, trained_rf_model, dummy_multiclass_data) -> None:
        X, y = dummy_multiclass_data
        shap_values, expected_value = compute_shap_values_tree_based(trained_rf_model, X[:20])

        n_samples, n_features = 20, 5
        n_classes = 3
        assert shap_values.shape == (n_samples, n_features, n_classes)
        assert expected_value.shape == (n_classes,)

    def test_expected_value_sums_to_approximately_one(
        self, trained_rf_model, dummy_multiclass_data
    ) -> None:
        X, y = dummy_multiclass_data
        _, expected_value = compute_shap_values_tree_based(trained_rf_model, X[:20])
        assert abs(expected_value.sum() - 1.0) < 0.01

    def test_shap_additivity_property(self, trained_rf_model, dummy_multiclass_data) -> None:
        """Uji fundamental SHAP: sum(shap_values untuk 1 sampel, 1 kelas) +
        expected_value[kelas] harus mendekati predict_proba model."""
        X, y = dummy_multiclass_data
        X_sample = X[:10]
        shap_values, expected_value = compute_shap_values_tree_based(trained_rf_model, X_sample)

        model_proba = trained_rf_model.predict_proba(X_sample)

        for sample_idx in range(len(X_sample)):
            for class_idx in range(3):
                reconstructed = shap_values[sample_idx, :, class_idx].sum() + expected_value[class_idx]
                actual = model_proba[sample_idx, class_idx]
                assert abs(reconstructed - actual) < 1e-4, (
                    f"Properti aditivitas SHAP gagal untuk sample={sample_idx}, "
                    f"class={class_idx}: reconstructed={reconstructed}, actual={actual}"
                )


class TestComputeMeanAbsShapPerFeature:
    def test_known_synthetic_values(self) -> None:
        shap_values = np.array([
            [[1.0, -1.0], [2.0, 0.0], [-3.0, 3.0]],
            [[1.0, 1.0], [-2.0, 0.0], [3.0, -3.0]],
        ])
        result = compute_mean_abs_shap_per_feature(shap_values)
        np.testing.assert_allclose(result, [1.0, 1.0, 3.0])

    def test_single_class_filter(self) -> None:
        shap_values = np.array([
            [[1.0, -5.0], [2.0, 0.0]],
        ])
        result_class0 = compute_mean_abs_shap_per_feature(shap_values, class_idx=0)
        np.testing.assert_allclose(result_class0, [1.0, 2.0])

        result_class1 = compute_mean_abs_shap_per_feature(shap_values, class_idx=1)
        np.testing.assert_allclose(result_class1, [5.0, 0.0])

    def test_output_length_matches_n_features(
        self, trained_rf_model, dummy_multiclass_data
    ) -> None:
        X, y = dummy_multiclass_data
        shap_values, _ = compute_shap_values_tree_based(trained_rf_model, X[:20])
        result = compute_mean_abs_shap_per_feature(shap_values)
        assert len(result) == 5


class TestRankFeaturesByImportance:
    def test_sorts_descending(self) -> None:
        importance = np.array([0.1, 0.5, 0.3])
        names = ["A", "B", "C"]
        ranked = rank_features_by_importance(importance, names)
        assert ranked == [("B", 0.5), ("C", 0.3), ("A", 0.1)]

    def test_preserves_all_features(self) -> None:
        importance = np.array([0.2, 0.2, 0.2])
        names = ["X", "Y", "Z"]
        ranked = rank_features_by_importance(importance, names)
        assert len(ranked) == 3
        assert set(name for name, _ in ranked) == {"X", "Y", "Z"}

    def test_top_feature_is_first(self, trained_rf_model, dummy_multiclass_data) -> None:
        X, y = dummy_multiclass_data
        shap_values, _ = compute_shap_values_tree_based(trained_rf_model, X[:20])
        importance = compute_mean_abs_shap_per_feature(shap_values)
        feature_names = [f"F{i}" for i in range(5)]
        ranked = rank_features_by_importance(importance, feature_names)

        values = [v for _, v in ranked]
        assert values == sorted(values, reverse=True)
