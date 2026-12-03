"""Uji unit untuk field_transfer (data lapangan tiruan kecil; tanpa data Ilorin asli)."""
import numpy as np
import openpyxl
import pytest

from geoelectric_ml import field_transfer as ft
from geoelectric_ml.config import SURVEY_CONFIG
from geoelectric_ml.forward_modelling import forward_model_schlumberger
from geoelectric_ml.geological_model import generate_single_model


@pytest.fixture()
def toy_files(tmp_path):
    # header sengaja ganda ("VES2" dua kali) seperti berkas sumber; pandas -> "VES2", "VES2.1"
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Half AB", "VES1", "VES2", "VES2"])
    ws.append([1, 10.0, 5.0, 50.0])
    ws.append([2, 8.0, 6.0, 40.0])
    ws.append([2, 9.0, 6.0, 44.0])
    ws.append([5, 20.0, 7.0, 90.0])
    p_ves = tmp_path / "ves.xlsx"
    wb.save(p_ves)

    wb2 = openpyxl.Workbook()
    ws2 = wb2.active
    ws2.append(["VES Number", "Easting (min)", "Northing (min)"])
    for i in (1, 2, 3):
        ws2.append([f"VES{i}", float(i), float(i + 3)])
    p_c = tmp_path / "c.xlsx"
    wb2.save(p_c)
    return p_ves, p_c


def test_load_fixes_duplicate_header_and_merges_overlap(toy_files):
    f = ft.load_ilorin_ves(*toy_files)
    assert f.renamed == {"VES2.1": "VES3"}
    assert f.names == ["VES1", "VES2", "VES3"]
    assert list(f.ab2) == [1.0, 2.0, 5.0]
    assert f.rho_a.shape == (3, 3)
    assert f.rho_a[0, 1] == pytest.approx(8.5)  # rerata dua pembacaan AB/2 = 2
    assert len(f.overlap_log_ratios) == 3


def test_noise_estimate_zero_for_identical_readings():
    out = ft.estimate_overlap_noise(np.zeros(10))
    assert out["sd_pct"] == 0 and out["frac_gt20"] == 0


def test_forward_at_ab2_matches_standard_grid():
    model = generate_single_model(np.random.default_rng(3), "Sand")
    curve = forward_model_schlumberger(model, SURVEY_CONFIG)
    assert np.allclose(curve.rho_apparent, ft.forward_at_ab2(model, curve.ab2))


def test_nn_distance_field_identical_to_synth_is_small():
    rng = np.random.default_rng(0)
    synth = rng.normal(size=(600, 5))
    out = ft.nn_distance_summary(synth, synth[:20] + 1e-6, n_holdout=100)
    assert out["frac_above_p95"] == 0.0


def test_majority_vote_and_fleiss_kappa():
    classes = ["A", "B"]
    full = np.array([["A", "A", "A"], ["B", "B", "B"]])
    win, n = ft.majority_vote(full, classes)
    assert list(win) == ["A", "B"] and list(n) == [3, 3]
    assert ft.fleiss_kappa(full, classes) == pytest.approx(1.0)
    split = np.array([["A", "B", "A"], ["B", "A", "B"], ["A", "A", "B"], ["B", "B", "A"]])
    assert ft.fleiss_kappa(split, classes) < 0.2
