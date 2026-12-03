"""
test_evaluation.py
====================

Unit test untuk modul `geoelectric_ml.evaluation`.

Tujuan
------
Memvalidasi:
1. Perhitungan metrik evaluasi (accuracy, precision, recall, F1, Kappa, MCC)
   benar terhadap kasus yang diketahui hasilnya secara manual.
2. Confusion matrix terbentuk dengan struktur yang benar.
3. Penanganan error eksplisit ketika model adalah placeholder string
   (dari trained_models_summary.pkl).
4. Fungsi robustness score dan identifikasi pasangan kelas paling confused.

Cara menjalankan:
    pytest src/tests/test_evaluation.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geoelectric_ml.evaluation import (
    EvaluationResult,
    compute_robustness_score,
    evaluate_model_on_test_set,
    identify_most_confused_class_pairs,
)


class TestEvaluateModelOnTestSet:
    def test_perfect_classifier_gives_perfect_metrics(self) -> None:
        X_train = np.array([[0.0], [1.0], [2.0]])
        y_train = np.array([0, 1, 2])
        model = DecisionTreeClassifier(random_state=42)
        model.fit(X_train, y_train)

        result = evaluate_model_on_test_set(
            model, X_train, y_train, ["A", "B", "C"], "test_dataset", "TestAlgo"
        )

        assert result.accuracy == 1.0
        assert result.f1_macro == 1.0
        assert result.cohen_kappa == 1.0
        assert result.mcc == 1.0
        np.testing.assert_array_equal(
            result.confusion_mat, np.eye(3, dtype=int)
        )

    def test_result_contains_correct_identity(self) -> None:
        X = np.array([[0.0], [1.0]])
        y = np.array([0, 1])
        model = DecisionTreeClassifier(random_state=42)
        model.fit(X, y)

        result = evaluate_model_on_test_set(
            model, X, y, ["Clay", "Sand"], "noise5", "RandomForest"
        )
        assert result.dataset_name == "noise5"
        assert result.algorithm_name == "RandomForest"
        assert result.class_names == ["Clay", "Sand"]

    def test_per_class_metrics_have_correct_length(self) -> None:
        n_classes = 4
        X = np.arange(n_classes).reshape(-1, 1).astype(float)
        y = np.arange(n_classes)
        model = DecisionTreeClassifier(random_state=42)
        model.fit(X, y)

        result = evaluate_model_on_test_set(
            model, X, y, ["A", "B", "C", "D"], "noise0", "DecisionTree"
        )
        assert len(result.precision_per_class) == n_classes
        assert len(result.recall_per_class) == n_classes
        assert len(result.f1_per_class) == n_classes

    def test_placeholder_string_model_raises_type_error(self) -> None:
        X = np.array([[0.0], [1.0]])
        y = np.array([0, 1])

        with pytest.raises(TypeError, match="placeholder string"):
            evaluate_model_on_test_set(
                "<MODEL_EXCLUDED_SEE_EXTERNAL_STORAGE>", X, y, ["A", "B"],
                "noise0", "DecisionTree"
            )

    def test_inference_time_is_positive(self) -> None:
        X = np.array([[0.0], [1.0], [2.0]])
        y = np.array([0, 1, 0])
        model = DecisionTreeClassifier(random_state=42)
        model.fit(X, y)

        result = evaluate_model_on_test_set(
            model, X, y, ["A", "B"], "noise0", "DecisionTree"
        )
        assert result.inference_time_seconds >= 0

    def test_confusion_matrix_row_sums_equal_class_counts(self) -> None:
        X = np.array([[0.0], [0.1], [1.0], [1.1], [2.0]])
        y = np.array([0, 0, 1, 1, 2])
        model = DecisionTreeClassifier(random_state=42)
        model.fit(X, y)

        result = evaluate_model_on_test_set(
            model, X, y, ["A", "B", "C"], "noise0", "DecisionTree"
        )
        row_sums = result.confusion_mat.sum(axis=1)
        expected_counts = np.array([2, 2, 1])
        np.testing.assert_array_equal(row_sums, expected_counts)


class TestRobustnessScore:
    def test_no_degradation_gives_score_one(self) -> None:
        assert compute_robustness_score(0.5, 0.5) == 1.0

    def test_total_degradation_gives_score_zero(self) -> None:
        assert compute_robustness_score(0.5, 0.0) == 0.0

    def test_partial_degradation_gives_intermediate_score(self) -> None:
        score = compute_robustness_score(0.5, 0.4)
        assert 0.0 < score < 1.0
        assert score == pytest.approx(0.8)

    def test_zero_baseline_returns_zero_not_error(self) -> None:
        assert compute_robustness_score(0.0, 0.0) == 0.0

    def test_improvement_gives_score_above_one(self) -> None:
        score = compute_robustness_score(0.4, 0.5)
        assert score > 1.0


class TestIdentifyMostConfusedClassPairs:
    def test_identifies_largest_off_diagonal_pairs(self) -> None:
        cm = np.array([
            [10, 20, 0],
            [1, 15, 2],
            [0, 0, 8],
        ])
        pairs = identify_most_confused_class_pairs(cm, ["A", "B", "C"], top_n=2)
        assert len(pairs) == 2
        assert pairs[0]["true_class"] == "A"
        assert pairs[0]["predicted_class"] == "B"
        assert pairs[0]["count"] == 20

    def test_diagonal_excluded(self) -> None:
        cm = np.array([[100, 0], [0, 100]])
        pairs = identify_most_confused_class_pairs(cm, ["A", "B"], top_n=5)
        assert len(pairs) == 0

    def test_top_n_limits_results(self) -> None:
        cm = np.array([
            [0, 5, 3],
            [2, 0, 1],
            [4, 6, 0],
        ])
        pairs = identify_most_confused_class_pairs(cm, ["A", "B", "C"], top_n=1)
        assert len(pairs) == 1
        assert pairs[0]["count"] == 6
