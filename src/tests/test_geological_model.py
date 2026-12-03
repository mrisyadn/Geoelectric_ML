"""
test_geological_model.py
=========================

Unit test untuk modul `geoelectric_ml.geological_model`.

Tujuan
------
Memvalidasi tiga properti ilmiah kritis dari generator model geologi
sintetik sebelum digunakan pada forward modelling (Notebook 2):

1. Reproducibility: seed sama -> hasil identik.
2. Validitas fisis: seluruh nilai resistivitas berada dalam rentang
   Telford yang telah dikonfigurasi (hard constraint, bukan sekadar
   "kebanyakan benar").
3. Validitas struktural: jumlah lapisan, posisi lapisan target, dan
   ketebalan selalu konsisten dengan `GeologicalModelConfig`.

Cara menjalankan (dari root proyek):
    pytest src/tests/test_geological_model.py -v
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from geoelectric_ml.config import GEOLOGICAL_MODEL_CONFIG, TARGET_LITHOLOGIES
from geoelectric_ml.geological_model import (
    compute_resistivity_contrast,
    generate_single_model,
    sample_lognormal_resistivity,
    sample_thickness,
)


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(2024)


class TestReproducibility:
    def test_same_seed_produces_identical_model(self) -> None:
        rng_a = np.random.default_rng(777)
        rng_b = np.random.default_rng(777)
        model_a = generate_single_model(rng_a, "Sand")
        model_b = generate_single_model(rng_b, "Sand")
        np.testing.assert_array_equal(model_a.resistivities, model_b.resistivities)
        np.testing.assert_array_equal(model_a.thicknesses, model_b.thicknesses)
        assert model_a.n_layers == model_b.n_layers

    def test_different_seed_produces_different_model(self) -> None:
        rng_a = np.random.default_rng(1)
        rng_b = np.random.default_rng(2)
        model_a = generate_single_model(rng_a, "Sand")
        model_b = generate_single_model(rng_b, "Sand")
        assert not np.array_equal(model_a.resistivities, model_b.resistivities)


class TestPhysicalValidity:
    @pytest.mark.parametrize("lithology_name", list(TARGET_LITHOLOGIES.keys()))
    def test_resistivity_within_telford_range(
        self, rng: np.random.Generator, lithology_name: str
    ) -> None:
        r = TARGET_LITHOLOGIES[lithology_name]
        samples = sample_lognormal_resistivity(rng, r, n_samples=50_000)
        assert samples.min() >= r.rho_min
        assert samples.max() <= r.rho_max

    def test_all_resistivities_positive(self, rng: np.random.Generator) -> None:
        for lithology_name in TARGET_LITHOLOGIES:
            model = generate_single_model(rng, lithology_name)
            assert np.all(model.resistivities > 0)

    def test_thickness_within_configured_range(self, rng: np.random.Generator) -> None:
        samples = sample_thickness(rng, GEOLOGICAL_MODEL_CONFIG, n_samples=10_000)
        assert samples.min() >= GEOLOGICAL_MODEL_CONFIG.thickness_min_m
        assert samples.max() <= GEOLOGICAL_MODEL_CONFIG.thickness_max_m


class TestStructuralValidity:
    def test_n_layers_within_configured_bounds(self, rng: np.random.Generator) -> None:
        for _ in range(200):
            model = generate_single_model(rng, "Clay")
            assert (
                GEOLOGICAL_MODEL_CONFIG.min_layers
                <= model.n_layers
                <= GEOLOGICAL_MODEL_CONFIG.max_layers
            )

    def test_target_layer_label_matches_input(self, rng: np.random.Generator) -> None:
        for lithology_name in TARGET_LITHOLOGIES:
            model = generate_single_model(rng, lithology_name)
            idx = GEOLOGICAL_MODEL_CONFIG.target_layer_index
            assert model.layer_labels[idx] == lithology_name
            assert model.target_lithology == lithology_name

    def test_thickness_array_length_consistent(self, rng: np.random.Generator) -> None:
        model = generate_single_model(rng, "Granite")
        assert len(model.thicknesses) == model.n_layers - 1

    def test_invalid_lithology_raises_value_error(
        self, rng: np.random.Generator
    ) -> None:
        with pytest.raises(ValueError, match="tidak dikenal"):
            generate_single_model(rng, "InvalidLithologyName")

    def test_resistivity_contrast_shape(self, rng: np.random.Generator) -> None:
        model = generate_single_model(rng, "Andesite")
        contrast = compute_resistivity_contrast(model)
        assert len(contrast) == model.n_layers - 1
        assert np.all(contrast > 0)


class TestDistributionShape:
    def test_lognormal_median_near_geometric_center(
        self, rng: np.random.Generator
    ) -> None:
        """Median sampel log-normal harus mendekati rata-rata geometris
        (sqrt(rho_min * rho_max)) sesuai desain parameterisasi mu di
        tengah ruang log."""
        r = TARGET_LITHOLOGIES["Sand"]
        samples = sample_lognormal_resistivity(rng, r, n_samples=50_000)
        expected_geometric_mean = np.sqrt(r.rho_min * r.rho_max)
        relative_error = abs(np.median(samples) - expected_geometric_mean) / (
            expected_geometric_mean
        )
        assert relative_error < 0.05  # toleransi 5%
