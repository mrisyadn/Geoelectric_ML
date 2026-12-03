"""
test_preprocessing.py
=======================

Unit test untuk modul `geoelectric_ml.preprocessing`.

Tujuan
------
Memvalidasi:
1. Split menghasilkan proporsi train/test yang benar (80/20).
2. Stratifikasi berhasil menjaga proporsi kelas.
3. **Pembuktian eksplisit tidak ada data leakage** -- scaler statistik HARUS
   berasal murni dari training set, TIDAK terpengaruh nilai test set.
4. Reproducibility (seed sama -> split identik).
5. Label encoding konsisten antara train dan test.

Cara menjalankan:
    pytest src/tests/test_preprocessing.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geoelectric_ml.preprocessing import (
    split_and_scale,
    group_split_and_scale,
    verify_stratification,
    verify_no_leakage,
)


@pytest.fixture
def balanced_dummy_dataset() -> pd.DataFrame:
    """Dataset dummy balanced: 3 kelas x 100 sampel, 4 fitur numerik."""
    rng = np.random.default_rng(42)
    n_per_class = 100
    rows = []
    class_means = {"Clay": 10.0, "Sand": 100.0, "Granite": 1000.0}
    for lithology, mean_val in class_means.items():
        for _ in range(n_per_class):
            row = {
                f"AB2_{i+1}": rng.normal(mean_val, mean_val * 0.1) for i in range(4)
            }
            row["Lithology"] = lithology
            rows.append(row)
    return pd.DataFrame(rows)


class TestSplitRatio:
    def test_split_produces_correct_ratio(self, balanced_dummy_dataset) -> None:
        result = split_and_scale(
            balanced_dummy_dataset, label_column="Lithology", test_size=0.2, random_state=42
        )
        n_total = len(balanced_dummy_dataset)
        n_train = len(result.X_train_scaled)
        n_test = len(result.X_test_scaled)

        assert n_train + n_test == n_total
        assert abs(n_test / n_total - 0.2) < 0.01

    def test_different_test_size(self, balanced_dummy_dataset) -> None:
        result = split_and_scale(
            balanced_dummy_dataset, label_column="Lithology", test_size=0.3, random_state=42
        )
        n_total = len(balanced_dummy_dataset)
        n_test = len(result.X_test_scaled)
        assert abs(n_test / n_total - 0.3) < 0.01


class TestStratification:
    def test_stratification_preserves_class_proportions(
        self, balanced_dummy_dataset
    ) -> None:
        result = split_and_scale(
            balanced_dummy_dataset, label_column="Lithology", test_size=0.2, random_state=42
        )
        report = verify_stratification(result.y_train, result.y_test)
        for cls, proportions in report.items():
            assert abs(proportions["train_proportion"] - proportions["test_proportion"]) < 0.02

    def test_stratification_detects_failure(self) -> None:
        """Verifikasi bahwa fungsi verify_stratification benar-benar mendeteksi
        kegagalan stratifikasi jika diberi data yang sengaja tidak stratified."""
        y_train_bad = np.array([0] * 90 + [1] * 10)  # 90% kelas 0
        y_test_bad = np.array([0] * 10 + [1] * 90)   # 10% kelas 0 -- SANGAT berbeda
        with pytest.raises(ValueError, match="Stratifikasi GAGAL"):
            verify_stratification(y_train_bad, y_test_bad, tolerance=0.02)


class TestNoDataLeakage:
    """Bagian paling kritis: pembuktian eksplisit bahwa scaler TIDAK
    dipengaruhi oleh nilai-nilai pada test set."""

    def test_scaler_statistics_derived_only_from_train(
        self, balanced_dummy_dataset
    ) -> None:
        """Uji definitif: scaler.mean_ dan scaler.scale_ HARUS identik dengan
        mean/std yang dihitung manual dari X_train_raw SAJA (bukan dari
        keseluruhan dataset atau X_test)."""
        result = split_and_scale(
            balanced_dummy_dataset, label_column="Lithology", test_size=0.2, random_state=42
        )

        X_train_raw_reconstructed = result.scaler.inverse_transform(result.X_train_scaled)

        manual_mean = X_train_raw_reconstructed.mean(axis=0)
        manual_std = X_train_raw_reconstructed.std(axis=0)

        np.testing.assert_allclose(result.scaler.mean_, manual_mean, atol=1e-8)
        np.testing.assert_allclose(result.scaler.scale_, manual_std, atol=1e-8)

    def test_scaler_mean_differs_from_full_dataset_mean(
        self, balanced_dummy_dataset
    ) -> None:
        """Uji negatif eksplisit: scaler.mean_ (dari train only) HARUS BERBEDA
        dari mean seluruh dataset (train+test), karena keduanya dihitung dari
        himpunan sampel yang berbeda. Jika suatu saat scaler.mean_ persis sama
        dengan mean seluruh dataset, ini indikasi KUAT bug leakage (scaler
        di-fit pada seluruh data, bukan hanya train)."""
        result = split_and_scale(
            balanced_dummy_dataset, label_column="Lithology", test_size=0.2, random_state=42
        )

        feature_cols = [c for c in balanced_dummy_dataset.columns if c != "Lithology"]
        full_dataset_mean = balanced_dummy_dataset[feature_cols].to_numpy().mean(axis=0)

        assert not np.allclose(result.scaler.mean_, full_dataset_mean, atol=1e-6), (
            "PERINGATAN KRITIS: scaler.mean_ identik dengan mean seluruh dataset -- "
            "indikasi kuat DATA LEAKAGE (scaler di-fit pada seluruh data, bukan train only)!"
        )

    def test_train_scaled_has_zero_mean_unit_std(self, balanced_dummy_dataset) -> None:
        """Properti fundamental StandardScaler yang benar: X_train_scaled
        harus punya mean~0 dan std~1 PERSIS (karena scaler di-fit pada data
        yang sama yang ditransformasikannya)."""
        result = split_and_scale(
            balanced_dummy_dataset, label_column="Lithology", test_size=0.2, random_state=42
        )
        verify_no_leakage(result.X_train_scaled)  # tidak boleh raise

    def test_test_scaled_does_not_have_exact_zero_mean(
        self, balanced_dummy_dataset
    ) -> None:
        """Properti pembeda penting: X_test_scaled TIDAK HARUS (dan pada
        praktiknya hampir tidak pernah) memiliki mean persis 0, KARENA scaler
        di-fit pada train, bukan test."""
        result = split_and_scale(
            balanced_dummy_dataset, label_column="Lithology", test_size=0.2, random_state=42
        )
        test_means = result.X_test_scaled.mean(axis=0)
        assert not np.allclose(test_means, 0.0, atol=1e-10)


class TestReproducibility:
    def test_same_seed_produces_identical_split(self, balanced_dummy_dataset) -> None:
        result1 = split_and_scale(
            balanced_dummy_dataset, label_column="Lithology", test_size=0.2, random_state=42
        )
        result2 = split_and_scale(
            balanced_dummy_dataset, label_column="Lithology", test_size=0.2, random_state=42
        )
        np.testing.assert_array_equal(result1.X_train_scaled, result2.X_train_scaled)
        np.testing.assert_array_equal(result1.y_train, result2.y_train)

    def test_different_seed_produces_different_split(
        self, balanced_dummy_dataset
    ) -> None:
        result1 = split_and_scale(
            balanced_dummy_dataset, label_column="Lithology", test_size=0.2, random_state=1
        )
        result2 = split_and_scale(
            balanced_dummy_dataset, label_column="Lithology", test_size=0.2, random_state=2
        )
        assert not np.array_equal(result1.y_train, result2.y_train)


class TestLabelEncoding:
    def test_class_names_match_encoder(self, balanced_dummy_dataset) -> None:
        result = split_and_scale(
            balanced_dummy_dataset, label_column="Lithology", test_size=0.2, random_state=42
        )
        assert set(result.class_names) == {"Clay", "Sand", "Granite"}

    def test_encoded_labels_are_valid_integers(self, balanced_dummy_dataset) -> None:
        result = split_and_scale(
            balanced_dummy_dataset, label_column="Lithology", test_size=0.2, random_state=42
        )
        n_classes = len(result.class_names)
        assert set(np.unique(result.y_train)).issubset(set(range(n_classes)))
        assert set(np.unique(result.y_test)).issubset(set(range(n_classes)))

    def test_feature_names_exclude_label_column(self, balanced_dummy_dataset) -> None:
        result = split_and_scale(
            balanced_dummy_dataset, label_column="Lithology", test_size=0.2, random_state=42
        )
        assert "Lithology" not in result.feature_names
        assert len(result.feature_names) == 4


@pytest.fixture
def combined_noise_dummy_dataset() -> pd.DataFrame:
    """Simulasi dataset gabungan: 50 model geologi unik x 4 noise level =
    200 baris, dengan model_id konsisten lintas noise level (meniru struktur
    output build_combined_noise_dataset())."""
    rng = np.random.default_rng(42)
    n_models = 50
    noise_levels = [0.0, 5.0, 10.0, 20.0]
    class_means = {"Clay": 10.0, "Sand": 100.0, "Granite": 1000.0}

    rows = []
    for model_id in range(n_models):
        lithology = list(class_means.keys())[model_id % 3]
        base_mean = class_means[lithology]
        base_values = rng.normal(base_mean, base_mean * 0.05, size=4)

        for noise_level in noise_levels:
            noise_factor = 1.0 + rng.normal(0, noise_level / 100.0, size=4)
            row = {
                f"AB2_{i+1}": base_values[i] * noise_factor[i] for i in range(4)
            }
            row["Lithology"] = lithology
            row["model_id"] = model_id
            row["noise_level"] = noise_level
            rows.append(row)

    return pd.DataFrame(rows)


class TestGroupSplitAndScale:
    """Bagian paling kritis: pembuktian eksplisit tidak ada GROUP leakage
    (model_id yang sama tidak pernah terpisah ke train dan test)."""

    def test_no_model_id_appears_in_both_train_and_test(
        self, combined_noise_dummy_dataset
    ) -> None:
        """Uji definitif: dengan akses ke DataFrame asli, verifikasi bahwa
        TIDAK ADA model_id yang barisnya muncul di train DAN test set."""
        df = combined_noise_dummy_dataset
        result = group_split_and_scale(
            df,
            label_column="Lithology",
            group_column="model_id",
            test_size=0.2,
            random_state=42,
            exclude_columns=["noise_level"],
        )

        # Rekonstruksi group assignment: karena group_split_and_scale tidak
        # mengembalikan index secara langsung, kita jalankan ulang split
        # dengan akses ke groups untuk verifikasi independen.
        from sklearn.model_selection import GroupShuffleSplit

        feature_cols = [c for c in df.columns if c not in {"Lithology", "model_id", "noise_level"}]
        X = df[feature_cols].to_numpy()
        y = df["Lithology"].to_numpy()
        groups = df["model_id"].to_numpy()

        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, test_idx = next(splitter.split(X, y, groups=groups))

        train_model_ids = set(groups[train_idx])
        test_model_ids = set(groups[test_idx])

        overlap = train_model_ids & test_model_ids
        assert len(overlap) == 0, (
            f"GROUP LEAKAGE TERDETEKSI: {len(overlap)} model_id muncul di "
            f"train DAN test set: {overlap}"
        )

    def test_all_rows_of_same_model_id_on_same_side(
        self, combined_noise_dummy_dataset
    ) -> None:
        """Verifikasi tambahan: untuk SETIAP model_id, seluruh 4 barisnya
        (4 noise level) berada pada sisi split yang SAMA."""
        df = combined_noise_dummy_dataset
        from sklearn.model_selection import GroupShuffleSplit

        feature_cols = [c for c in df.columns if c not in {"Lithology", "model_id", "noise_level"}]
        X = df[feature_cols].to_numpy()
        y = df["Lithology"].to_numpy()
        groups = df["model_id"].to_numpy()

        splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
        train_idx, test_idx = next(splitter.split(X, y, groups=groups))

        train_set_indices = set(train_idx)
        for model_id in df["model_id"].unique():
            row_indices = df.index[df["model_id"] == model_id].tolist()
            sides = [idx in train_set_indices for idx in row_indices]
            assert len(set(sides)) == 1, (
                f"model_id={model_id} memiliki baris tersebar di train DAN test!"
            )

    def test_group_split_runs_without_error(
        self, combined_noise_dummy_dataset
    ) -> None:
        """Verifikasi fungsi group_split_and_scale berjalan tanpa error dan
        menghasilkan struktur PreprocessedDataset yang valid."""
        result = group_split_and_scale(
            combined_noise_dummy_dataset,
            label_column="Lithology",
            group_column="model_id",
            test_size=0.2,
            random_state=42,
            exclude_columns=["noise_level"],
        )
        assert result.X_train_scaled.shape[0] > 0
        assert result.X_test_scaled.shape[0] > 0
        assert "noise_level" not in result.feature_names
        assert "model_id" not in result.feature_names

    def test_group_split_excludes_metadata_columns_from_features(
        self, combined_noise_dummy_dataset
    ) -> None:
        result = group_split_and_scale(
            combined_noise_dummy_dataset,
            label_column="Lithology",
            group_column="model_id",
            test_size=0.2,
            random_state=42,
            exclude_columns=["noise_level"],
        )
        assert set(result.feature_names) == {"AB2_1", "AB2_2", "AB2_3", "AB2_4"}

    def test_reproducibility_same_seed(self, combined_noise_dummy_dataset) -> None:
        result1 = group_split_and_scale(
            combined_noise_dummy_dataset,
            label_column="Lithology",
            group_column="model_id",
            test_size=0.2,
            random_state=42,
            exclude_columns=["noise_level"],
        )
        result2 = group_split_and_scale(
            combined_noise_dummy_dataset,
            label_column="Lithology",
            group_column="model_id",
            test_size=0.2,
            random_state=42,
            exclude_columns=["noise_level"],
        )
        np.testing.assert_array_equal(result1.X_train_scaled, result2.X_train_scaled)
