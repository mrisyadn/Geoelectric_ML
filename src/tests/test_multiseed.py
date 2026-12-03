"""Uji reproduksi `multiseed` terhadap dataset Notebook 3 (seed 42), skala kecil."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from geoelectric_ml import multiseed as ms  # noqa: E402


def test_baseline_reproduces_notebook3_for_seed42_prefix():
    ref = ROOT / "data" / "processed" / "dataset_noise0.csv"
    if not ref.exists():
        import pytest
        pytest.skip("dataset_noise0.csv tidak tersedia")
    df = ms.generate_baseline_dataframe(42, n_samples_per_class=2000)
    ref_df = pd.read_csv(ref)
    np.testing.assert_allclose(
        df.drop(columns="Lithology").to_numpy(),
        ref_df.drop(columns="Lithology").to_numpy(), rtol=1e-9,
    )
    assert (df["Lithology"].to_numpy() == ref_df["Lithology"].to_numpy()).all()


def test_different_seeds_differ():
    a = ms.generate_baseline_dataframe(1, n_samples_per_class=5)
    b = ms.generate_baseline_dataframe(2, n_samples_per_class=5)
    assert not np.allclose(a.drop(columns="Lithology").to_numpy(), b.drop(columns="Lithology").to_numpy())
