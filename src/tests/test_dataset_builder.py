"""
test_dataset_builder.py
=========================

Unit test untuk modul `geoelectric_ml.dataset_builder`.

Tujuan
------
Memvalidasi:
1. Konversi kurva -> DataFrame konsisten dan benar secara struktural.
2. Noise multiplikatif Gaussian diterapkan sesuai teori (mean 0, skala sesuai
   sigma yang diberikan), termasuk properti statistik pada sampel besar.
3. Reproducibility noise (seed sama -> hasil identik).
4. Non-mutation (fungsi tidak mengubah DataFrame input).
5. Validasi class balance.

Cara menjalankan:
    pytest src/tests/test_dataset_builder.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geoelectric_ml.dataset_builder import (
    add_multiplicative_gaussian_noise,
    build_combined_noise_dataset,
    curves_to_dataframe,
    validate_dataset_balance,
)
from geoelectric_ml.forward_modelling import ApparentResistivityCurve


def _make_dummy_curve(rho_values: list[float], lithology: str) -> ApparentResistivityCurve:
    ab2 = np.array([1.5, 5.0, 15.0, 50.0, 150.0][: len(rho_values)])
    return ApparentResistivityCurve(
        ab2=ab2, rho_apparent=np.array(rho_values), target_lithology=lithology
    )


@pytest.fixture
def dummy_curves() -> list[ApparentResistivityCurve]:
    return [
        _make_dummy_curve([10.0, 20.0, 30.0, 40.0, 50.0], "Clay"),
        _make_dummy_curve([100.0, 200.0, 300.0, 400.0, 500.0], "Sand"),
        _make_dummy_curve([1000.0, 2000.0, 3000.0, 4000.0, 5000.0], "Granite"),
    ]


class TestCurvesToDataframe:
    def test_output_has_correct_columns(self, dummy_curves) -> None:
        df = curves_to_dataframe(dummy_curves)
        expected_cols = ["AB2_1", "AB2_2", "AB2_3", "AB2_4", "AB2_5", "Lithology"]
        assert list(df.columns) == expected_cols

    def test_output_has_correct_row_count(self, dummy_curves) -> None:
        df = curves_to_dataframe(dummy_curves)
        assert len(df) == len(dummy_curves)

    def test_values_match_source_curves(self, dummy_curves) -> None:
        df = curves_to_dataframe(dummy_curves)
        np.testing.assert_array_equal(
            df.loc[0, ["AB2_1", "AB2_2", "AB2_3", "AB2_4", "AB2_5"]].values,
            [10.0, 20.0, 30.0, 40.0, 50.0],
        )
        assert df.loc[0, "Lithology"] == "Clay"

    def test_empty_list_raises_error(self) -> None:
        with pytest.raises(ValueError, match="tidak boleh kosong"):
            curves_to_dataframe([])

    def test_inconsistent_ab2_raises_error(self) -> None:
        curve1 = ApparentResistivityCurve(
            ab2=np.array([1.5, 5.0]), rho_apparent=np.array([10.0, 20.0]), target_lithology="Clay"
        )
        curve2 = ApparentResistivityCurve(
            ab2=np.array([1.5, 6.0]), rho_apparent=np.array([10.0, 20.0]), target_lithology="Sand"
        )
        with pytest.raises(ValueError, match="tidak konsisten"):
            curves_to_dataframe([curve1, curve2])


class TestMultiplicativeGaussianNoise:
    def test_zero_noise_preserves_values(self, dummy_curves) -> None:
        df = curves_to_dataframe(dummy_curves)
        rng = np.random.default_rng(42)
        df_noisy, report = add_multiplicative_gaussian_noise(df, 0.0, rng)
        pd.testing.assert_frame_equal(df, df_noisy)
        assert report.n_values_clipped == 0

    def test_noise_reproducibility_same_seed(self, dummy_curves) -> None:
        df = curves_to_dataframe(dummy_curves)
        rng1 = np.random.default_rng(123)
        rng2 = np.random.default_rng(123)
        df_noisy1, _ = add_multiplicative_gaussian_noise(df, 10.0, rng1)
        df_noisy2, _ = add_multiplicative_gaussian_noise(df, 10.0, rng2)
        pd.testing.assert_frame_equal(df_noisy1, df_noisy2)

    def test_noise_does_not_mutate_input(self, dummy_curves) -> None:
        df = curves_to_dataframe(dummy_curves)
        df_original = df.copy()
        rng = np.random.default_rng(42)
        _, _ = add_multiplicative_gaussian_noise(df, 10.0, rng)
        pd.testing.assert_frame_equal(df, df_original)

    def test_noise_statistical_properties_large_sample(self) -> None:
        """Untuk sampel besar, noise factor (rho_noisy/rho_original - 1)
        harus punya mean ~0 dan std ~sigma (properti Gaussian dasar)."""
        n_samples = 20_000
        rho_constant = 100.0
        curves = [
            _make_dummy_curve([rho_constant] * 3, "Test") for _ in range(n_samples)
        ]
        df = curves_to_dataframe(curves)
        rng = np.random.default_rng(42)
        noise_level = 10.0
        df_noisy, report = add_multiplicative_gaussian_noise(df, noise_level, rng)

        noise_factor = (df_noisy["AB2_1"].to_numpy() / rho_constant) - 1.0
        assert abs(noise_factor.mean()) < 0.01  # mean mendekati 0
        assert abs(noise_factor.std() - noise_level / 100.0) < 0.01  # std mendekati sigma

    def test_clipping_report_accurate(self) -> None:
        """Dengan noise level sangat tinggi (100%), sebagian nilai harus
        di-clip -- verifikasi laporan clipping akurat."""
        n_samples = 5_000
        curves = [_make_dummy_curve([10.0], "Test") for _ in range(n_samples)]
        df = curves_to_dataframe(curves)
        rng = np.random.default_rng(42)
        df_noisy, report = add_multiplicative_gaussian_noise(df, 100.0, rng)

        assert report.noise_level_percent == 100.0
        assert report.total_values == n_samples
        # Dengan sigma=1.0, sekitar 15-16% realisasi akan negatif (P(N(0,1) < -1))
        assert report.n_values_clipped > 0
        assert 0 < report.clipping_rate_percent < 30
        # Verifikasi tidak ada nilai non-positif yang lolos
        assert (df_noisy["AB2_1"] > 0).all()

    def test_custom_feature_columns(self, dummy_curves) -> None:
        df = curves_to_dataframe(dummy_curves)
        rng = np.random.default_rng(42)
        df_noisy, _ = add_multiplicative_gaussian_noise(
            df, 10.0, rng, feature_columns=["AB2_1"]
        )
        # AB2_2 tidak diberi noise, harus identik dengan sumber
        np.testing.assert_array_equal(df["AB2_2"].values, df_noisy["AB2_2"].values)
        # AB2_1 seharusnya berubah (kecuali kebetulan noise persis 0)
        assert not np.array_equal(df["AB2_1"].values, df_noisy["AB2_1"].values)

    def test_negative_noise_level_raises_error(self, dummy_curves) -> None:
        df = curves_to_dataframe(dummy_curves)
        rng = np.random.default_rng(42)
        with pytest.raises(ValueError, match="tidak boleh negatif"):
            add_multiplicative_gaussian_noise(df, -5.0, rng)


class TestDatasetBalanceValidation:
    def test_balanced_dataset_passes(self) -> None:
        df = pd.DataFrame({"Lithology": ["Clay"] * 10 + ["Sand"] * 10})
        validate_dataset_balance(df)  # tidak boleh raise

    def test_imbalanced_dataset_raises_error(self) -> None:
        df = pd.DataFrame({"Lithology": ["Clay"] * 10 + ["Sand"] * 5})
        with pytest.raises(ValueError, match="TIDAK balanced"):
            validate_dataset_balance(df)


class TestBuildCombinedNoiseDataset:
    def test_combined_has_correct_total_rows(self, dummy_curves) -> None:
        df_base = curves_to_dataframe(dummy_curves)
        rng = np.random.default_rng(42)
        df_noise5, _ = add_multiplicative_gaussian_noise(df_base, 5.0, rng)
        df_noise10, _ = add_multiplicative_gaussian_noise(df_base, 10.0, rng)

        df_combined = build_combined_noise_dataset(
            {0.0: df_base, 5.0: df_noise5, 10.0: df_noise10}
        )
        assert len(df_combined) == len(df_base) * 3

    def test_combined_has_model_id_and_noise_level_columns(self, dummy_curves) -> None:
        df_base = curves_to_dataframe(dummy_curves)
        df_combined = build_combined_noise_dataset({0.0: df_base})
        assert "model_id" in df_combined.columns
        assert "noise_level" in df_combined.columns

    def test_model_id_consistent_across_noise_levels(self, dummy_curves) -> None:
        """Bukti eksplisit: model_id yang sama pada level noise berbeda
        HARUS merujuk sampel dengan Lithology yang sama (karena berasal dari
        model geologi yang identik, hanya beda realisasi noise)."""
        df_base = curves_to_dataframe(dummy_curves)
        rng = np.random.default_rng(42)
        df_noise5, _ = add_multiplicative_gaussian_noise(df_base, 5.0, rng)

        df_combined = build_combined_noise_dataset({0.0: df_base, 5.0: df_noise5})

        for model_id in df_combined["model_id"].unique():
            subset = df_combined[df_combined["model_id"] == model_id]
            assert subset["Lithology"].nunique() == 1, (
                f"model_id={model_id} memiliki Lithology berbeda antar noise level -- "
                f"indikasi model_id tidak konsisten sebagai group key!"
            )

    def test_n_unique_model_ids_matches_source_rows(self, dummy_curves) -> None:
        df_base = curves_to_dataframe(dummy_curves)
        rng = np.random.default_rng(42)
        df_noise5, _ = add_multiplicative_gaussian_noise(df_base, 5.0, rng)

        df_combined = build_combined_noise_dataset({0.0: df_base, 5.0: df_noise5})
        assert df_combined["model_id"].nunique() == len(df_base)

    def test_empty_dict_raises_error(self) -> None:
        with pytest.raises(ValueError, match="tidak boleh kosong"):
            build_combined_noise_dataset({})

    def test_inconsistent_row_counts_raises_error(self, dummy_curves) -> None:
        df_base = curves_to_dataframe(dummy_curves)
        df_shorter = df_base.iloc[:1].copy()  # sengaja dibuat beda jumlah baris
        with pytest.raises(ValueError, match="tidak konsisten"):
            build_combined_noise_dataset({0.0: df_base, 5.0: df_shorter})
