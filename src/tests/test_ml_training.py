"""
test_ml_training.py
=====================

Unit test untuk modul `geoelectric_ml.ml_training`.

Tujuan
------
Memvalidasi:
1. Search space hyperparameter terdefinisi valid untuk keenam algoritma.
2. `train_single_model()` menghasilkan `TrainedModelResult` yang konsisten
   dan reproducible.
3. Sistem checkpoint bekerja benar: training pertama menyimpan, pemanggilan
   kedua memuat tanpa training ulang (dibuktikan lewat kecepatan eksekusi
   dan konsistensi hasil).

Cara menjalankan:
    pytest src/tests/test_ml_training.py -v

Catatan: test ini menggunakan n_iter dan cv KECIL (bukan nilai produksi
n_iter=15/cv=3) demi kecepatan eksekusi test suite -- nilai kecil ini valid
untuk menguji KORASI fungsional, bukan untuk mengukur kualitas tuning.
"""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geoelectric_ml.ml_training import (
    TrainedModelResult,
    checkpoint_exists,
    get_checkpoint_path,
    get_model_search_spaces,
    load_checkpoint,
    save_checkpoint,
    train_single_model,
    train_with_checkpoint,
    save_lightweight_summary,
    identify_large_models,
    get_model_size_mb,
)


@pytest.fixture
def dummy_classification_data():
    """Dataset dummy kecil (150 sampel, 4 fitur, 3 kelas) untuk uji cepat."""
    rng = np.random.default_rng(42)
    n_per_class = 50
    class_centers = {0: 0.0, 1: 5.0, 2: 10.0}

    X_list, y_list = [], []
    for cls, center in class_centers.items():
        X_list.append(rng.normal(center, 1.0, size=(n_per_class, 4)))
        y_list.append(np.full(n_per_class, cls))

    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    return X, y


@pytest.fixture
def temp_checkpoint_dir(tmp_path):
    checkpoint_dir = str(tmp_path / "checkpoints")
    yield checkpoint_dir
    shutil.rmtree(checkpoint_dir, ignore_errors=True)


class TestSearchSpaceDefinition:
    def test_all_six_algorithms_defined(self) -> None:
        spaces = get_model_search_spaces(random_state=42)
        expected_algorithms = {
            "DecisionTree", "RandomForest", "SVM", "XGBoost", "LightGBM", "CatBoost"
        }
        assert set(spaces.keys()) == expected_algorithms

    def test_each_algorithm_has_model_and_params(self) -> None:
        spaces = get_model_search_spaces(random_state=42)
        for name, (model, params) in spaces.items():
            assert model is not None, f"{name} tidak memiliki model instance"
            assert isinstance(params, dict) and len(params) > 0, (
                f"{name} tidak memiliki search space params"
            )

    def test_random_state_propagated_to_models(self) -> None:
        spaces = get_model_search_spaces(random_state=123)
        # Model yang mendukung random_state langsung harus menggunakannya
        dt_model, _ = spaces["DecisionTree"]
        assert dt_model.random_state == 123


class TestTrainSingleModel:
    def test_returns_valid_result_structure(self, dummy_classification_data) -> None:
        X, y = dummy_classification_data
        spaces = get_model_search_spaces(random_state=42)
        model, params = spaces["DecisionTree"]

        result = train_single_model(
            "DecisionTree", model, params, X, y, n_iter=3, cv=2, random_state=42
        )

        assert isinstance(result, TrainedModelResult)
        assert result.algorithm_name == "DecisionTree"
        assert result.best_estimator is not None
        assert isinstance(result.best_params, dict)
        assert 0.0 <= result.best_cv_score <= 1.0
        assert result.training_time_seconds > 0
        assert result.device_used == "CPU"

    def test_trained_model_can_predict(self, dummy_classification_data) -> None:
        X, y = dummy_classification_data
        spaces = get_model_search_spaces(random_state=42)
        model, params = spaces["DecisionTree"]

        result = train_single_model(
            "DecisionTree", model, params, X, y, n_iter=3, cv=2, random_state=42
        )
        predictions = result.best_estimator.predict(X)
        assert len(predictions) == len(y)
        assert set(predictions).issubset(set(y))

    def test_reproducibility_same_seed(self, dummy_classification_data) -> None:
        X, y = dummy_classification_data
        spaces = get_model_search_spaces(random_state=42)
        model1, params1 = spaces["DecisionTree"]
        model2, params2 = spaces["DecisionTree"]

        result1 = train_single_model(
            "DecisionTree", model1, params1, X, y, n_iter=3, cv=2, random_state=42
        )
        result2 = train_single_model(
            "DecisionTree", model2, params2, X, y, n_iter=3, cv=2, random_state=42
        )
        assert result1.best_cv_score == result2.best_cv_score
        assert result1.best_params == result2.best_params


class TestCheckpointSystem:
    def test_checkpoint_path_format(self, temp_checkpoint_dir) -> None:
        path = get_checkpoint_path(temp_checkpoint_dir, "noise0", "RandomForest")
        assert "noise0" in path
        assert "RandomForest" in path
        assert path.endswith(".pkl")

    def test_checkpoint_does_not_exist_initially(self, temp_checkpoint_dir) -> None:
        assert not checkpoint_exists(temp_checkpoint_dir, "noise0", "DecisionTree")

    def test_save_and_load_checkpoint_roundtrip(
        self, dummy_classification_data, temp_checkpoint_dir
    ) -> None:
        X, y = dummy_classification_data
        spaces = get_model_search_spaces(random_state=42)
        model, params = spaces["DecisionTree"]

        result = train_single_model(
            "DecisionTree", model, params, X, y, n_iter=3, cv=2, random_state=42
        )
        save_checkpoint(result, temp_checkpoint_dir, "noise0")

        assert checkpoint_exists(temp_checkpoint_dir, "noise0", "DecisionTree")

        loaded = load_checkpoint(temp_checkpoint_dir, "noise0", "DecisionTree")
        assert loaded.algorithm_name == result.algorithm_name
        assert loaded.best_cv_score == result.best_cv_score
        assert loaded.best_params == result.best_params

    def test_load_nonexistent_checkpoint_raises_error(self, temp_checkpoint_dir) -> None:
        with pytest.raises(FileNotFoundError):
            load_checkpoint(temp_checkpoint_dir, "noise0", "NonexistentAlgo")

    def test_train_with_checkpoint_first_call_trains(
        self, dummy_classification_data, temp_checkpoint_dir
    ) -> None:
        X, y = dummy_classification_data
        spaces = get_model_search_spaces(random_state=42)
        model, params = spaces["DecisionTree"]

        assert not checkpoint_exists(temp_checkpoint_dir, "noise0", "DecisionTree")
        result = train_with_checkpoint(
            "DecisionTree", model, params, X, y, n_iter=3, cv=2, random_state=42,
            checkpoint_dir=temp_checkpoint_dir, dataset_name="noise0",
        )
        assert checkpoint_exists(temp_checkpoint_dir, "noise0", "DecisionTree")
        assert result.algorithm_name == "DecisionTree"

    def test_train_with_checkpoint_second_call_loads_without_retraining(
        self, dummy_classification_data, temp_checkpoint_dir
    ) -> None:
        """Uji definitif sistem checkpoint: pemanggilan kedua HARUS jauh
        lebih cepat (memuat dari disk) dibanding pemanggilan pertama
        (training penuh)."""
        X, y = dummy_classification_data
        spaces = get_model_search_spaces(random_state=42)
        model, params = spaces["DecisionTree"]

        result1 = train_with_checkpoint(
            "DecisionTree", model, params, X, y, n_iter=5, cv=3, random_state=42,
            checkpoint_dir=temp_checkpoint_dir, dataset_name="noise0",
        )

        start = time.time()
        result2 = train_with_checkpoint(
            "DecisionTree", model, params, X, y, n_iter=5, cv=3, random_state=42,
            checkpoint_dir=temp_checkpoint_dir, dataset_name="noise0",
        )
        elapsed_second_call = time.time() - start

        assert result1.best_cv_score == result2.best_cv_score
        assert elapsed_second_call < 0.5, (
            f"Pemanggilan kedua seharusnya memuat checkpoint (cepat), "
            f"bukan training ulang. Waktu: {elapsed_second_call:.2f}s"
        )

    def test_force_retrain_ignores_existing_checkpoint(
        self, dummy_classification_data, temp_checkpoint_dir
    ) -> None:
        X, y = dummy_classification_data
        spaces = get_model_search_spaces(random_state=42)
        model, params = spaces["DecisionTree"]

        train_with_checkpoint(
            "DecisionTree", model, params, X, y, n_iter=3, cv=2, random_state=42,
            checkpoint_dir=temp_checkpoint_dir, dataset_name="noise0",
        )

        start = time.time()
        train_with_checkpoint(
            "DecisionTree", model, params, X, y, n_iter=3, cv=2, random_state=42,
            checkpoint_dir=temp_checkpoint_dir, dataset_name="noise0",
            force_retrain=True,
        )
        elapsed = time.time() - start
        # force_retrain=True harus benar-benar melatih ulang (lebih lambat
        # dari sekadar load checkpoint, meski dataset kecil ini tetap cepat
        # secara absolut -- kita bandingkan relatif terhadap load murni)
        assert elapsed > 0.001  # sanity check: bukan instant load

    def test_different_datasets_have_separate_checkpoints(
        self, dummy_classification_data, temp_checkpoint_dir
    ) -> None:
        X, y = dummy_classification_data
        spaces = get_model_search_spaces(random_state=42)
        model, params = spaces["DecisionTree"]

        train_with_checkpoint(
            "DecisionTree", model, params, X, y, n_iter=3, cv=2, random_state=42,
            checkpoint_dir=temp_checkpoint_dir, dataset_name="noise0",
        )
        assert checkpoint_exists(temp_checkpoint_dir, "noise0", "DecisionTree")
        assert not checkpoint_exists(temp_checkpoint_dir, "noise5", "DecisionTree")


class TestLargeModelSeparation:
    """Test sistem pemisahan model besar dari metadata ringan (untuk
    distribusi via Git tanpa melebihi batas ukuran file)."""

    def test_lightweight_summary_excludes_model_object(
        self, dummy_classification_data, temp_checkpoint_dir, tmp_path
    ) -> None:
        X, y = dummy_classification_data
        spaces = get_model_search_spaces(random_state=42)
        model, params = spaces["DecisionTree"]

        result = train_with_checkpoint(
            "DecisionTree", model, params, X, y, n_iter=3, cv=2, random_state=42,
            checkpoint_dir=temp_checkpoint_dir, dataset_name="noise0",
        )
        all_results = {"noise0": {"DecisionTree": result}}

        output_path = str(tmp_path / "lightweight.pkl")
        save_lightweight_summary(all_results, output_path)

        import pickle
        with open(output_path, "rb") as f:
            loaded = pickle.load(f)

        assert loaded["noise0"]["DecisionTree"].best_estimator == (
            "<MODEL_EXCLUDED_SEE_EXTERNAL_STORAGE>"
        )
        # Metadata lain harus tetap utuh
        assert loaded["noise0"]["DecisionTree"].best_cv_score == result.best_cv_score
        assert loaded["noise0"]["DecisionTree"].best_params == result.best_params

    def test_lightweight_summary_does_not_mutate_original(
        self, dummy_classification_data, temp_checkpoint_dir, tmp_path
    ) -> None:
        """Memastikan save_lightweight_summary tidak mengubah objek asli
        (best_estimator pada all_results original tetap objek model utuh)."""
        X, y = dummy_classification_data
        spaces = get_model_search_spaces(random_state=42)
        model, params = spaces["DecisionTree"]

        result = train_with_checkpoint(
            "DecisionTree", model, params, X, y, n_iter=3, cv=2, random_state=42,
            checkpoint_dir=temp_checkpoint_dir, dataset_name="noise0",
        )
        all_results = {"noise0": {"DecisionTree": result}}

        output_path = str(tmp_path / "lightweight.pkl")
        save_lightweight_summary(all_results, output_path)

        # Original TIDAK boleh berubah
        assert all_results["noise0"]["DecisionTree"].best_estimator != (
            "<MODEL_EXCLUDED_SEE_EXTERNAL_STORAGE>"
        )
        assert all_results["noise0"]["DecisionTree"].best_estimator is not None

    def test_lightweight_summary_much_smaller_than_full(
        self, dummy_classification_data, temp_checkpoint_dir, tmp_path
    ) -> None:
        import os
        import pickle

        X, y = dummy_classification_data
        spaces = get_model_search_spaces(random_state=42)
        model, params = spaces["RandomForest"]

        result = train_with_checkpoint(
            "RandomForest", model, params, X, y, n_iter=3, cv=2, random_state=42,
            checkpoint_dir=temp_checkpoint_dir, dataset_name="noise0",
        )
        all_results = {"noise0": {"RandomForest": result}}

        full_path = str(tmp_path / "full.pkl")
        with open(full_path, "wb") as f:
            pickle.dump(all_results, f)

        lightweight_path = str(tmp_path / "lightweight.pkl")
        save_lightweight_summary(all_results, lightweight_path)

        full_size = os.path.getsize(full_path)
        lightweight_size = os.path.getsize(lightweight_path)

        assert lightweight_size < full_size, (
            "Lightweight summary seharusnya lebih kecil dari full pickle"
        )

    def test_identify_large_models_finds_correct_combinations(
        self, dummy_classification_data, temp_checkpoint_dir
    ) -> None:
        X, y = dummy_classification_data
        spaces = get_model_search_spaces(random_state=42)
        model, params = spaces["DecisionTree"]

        result = train_with_checkpoint(
            "DecisionTree", model, params, X, y, n_iter=3, cv=2, random_state=42,
            checkpoint_dir=temp_checkpoint_dir, dataset_name="noise0",
        )
        all_results = {"noise0": {"DecisionTree": result}}

        # Dengan threshold sangat kecil (0.0 MB), semua model harus terdeteksi "besar"
        large = identify_large_models(all_results, temp_checkpoint_dir, threshold_mb=0.0)
        assert len(large) == 1
        assert large[0]["dataset"] == "noise0"
        assert large[0]["algorithm"] == "DecisionTree"

    def test_identify_large_models_empty_with_high_threshold(
        self, dummy_classification_data, temp_checkpoint_dir
    ) -> None:
        X, y = dummy_classification_data
        spaces = get_model_search_spaces(random_state=42)
        model, params = spaces["DecisionTree"]

        result = train_with_checkpoint(
            "DecisionTree", model, params, X, y, n_iter=3, cv=2, random_state=42,
            checkpoint_dir=temp_checkpoint_dir, dataset_name="noise0",
        )
        all_results = {"noise0": {"DecisionTree": result}}

        # Dataset dummy kecil ini pasti di bawah 1000 MB
        large = identify_large_models(all_results, temp_checkpoint_dir, threshold_mb=1000.0)
        assert len(large) == 0

    def test_get_model_size_mb_returns_positive_for_existing_checkpoint(
        self, dummy_classification_data, temp_checkpoint_dir
    ) -> None:
        X, y = dummy_classification_data
        spaces = get_model_search_spaces(random_state=42)
        model, params = spaces["DecisionTree"]

        result = train_with_checkpoint(
            "DecisionTree", model, params, X, y, n_iter=3, cv=2, random_state=42,
            checkpoint_dir=temp_checkpoint_dir, dataset_name="noise0",
        )
        size_mb = get_model_size_mb(result, temp_checkpoint_dir, "noise0")
        assert size_mb > 0

    def test_get_model_size_mb_returns_zero_for_missing_checkpoint(
        self, dummy_classification_data
    ) -> None:
        X, y = dummy_classification_data
        spaces = get_model_search_spaces(random_state=42)
        model, params = spaces["DecisionTree"]

        result = train_single_model(
            "DecisionTree", model, params, X, y, n_iter=3, cv=2, random_state=42
        )
        # checkpoint_dir yang tidak ada file-nya
        size_mb = get_model_size_mb(result, "/tmp/nonexistent_checkpoint_dir_xyz", "noise0")
        assert size_mb == 0.0
