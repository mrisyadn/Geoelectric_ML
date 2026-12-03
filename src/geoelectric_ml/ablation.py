"""
ablation.py
===========

Eksperimen ablasi generator model geologi (Notebook 10): menguji secara
kausal apakah lapisan dalam yang dibangkitkan acak (variabel pengganggu /
*nuisance*) menjelaskan batas atas akurasi dan kesalahan dominan
Andesite -> Granite yang ditemukan pada analisis pasca-hoc (Notebook 9).

Tujuan ilmiah
-------------
Analisis pasca-hoc bersifat korelasional (laju salah per litologi lapisan
ketiga). Ablasi bersifat interventif: struktur lapisan dalam diubah secara
terkontrol pada generator, seluruh rantai (data -> split -> model) diulang,
dan perubahan kinerja diuji secara statistik lintas seed.

Varian generator (lapisan 1 = overburden, lapisan 2 = target, selalu sama)
----------------------------------------------------------------------------
- ``baseline``      : generator asli (2-4 lapisan; lapisan dalam acak).
- ``no_deep``       : lapisan dalam DIHILANGKAN; semua model 2 lapisan
                      (target = half-space).
- ``locked_deep``   : lapisan dalam DIKUNCI; semua model 3 lapisan dengan
                      half-space ketiga bernilai tetap (5.000 Ohm.m = rerata
                      geometrik rentang basement) sehingga tidak membawa
                      variasi acak.
- ``random_deep_3`` : semua model 3 lapisan dengan half-space ketiga litologi
                      lain acak (kontrol: struktur tetap, isi lapisan acak).

Interpretasi pembanding
-----------------------
- baseline -> no_deep / locked_deep: dampak MENGHILANGKAN ketidakpastian
  lapisan dalam.
- locked_deep vs random_deep_3: dampak KEACAKAN isi lapisan dalam pada
  struktur yang sama (3 lapisan).

Asumsi dan keterbatasan
-----------------------
- Hiperparameter tetap dari tuning seed 42 pada data baseline (per algoritma
  dan level noise); varian ablasi tidak dituning ulang. Ini dapat
  menguntungkan baseline dan karenanya konservatif terhadap hipotesis
  (peningkatan kinerja ablasi cenderung diremehkan).
- Nilai kunci 5.000 Ohm.m adalah pilihan desain; hasil tidak diuji terhadap
  nilai kunci lain.
- Hanya level noise 0% yang dijalankan (biaya komputasi); ketahanan kesimpulan terhadap noise tidak diuji.

Kompleksitas
------------
O(S x V x L x A x T_fit): S seed, V varian, L level noise, A algoritma.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
)

from geoelectric_ml.config import (
    BASEMENT_RANGE,
    DATASET_CONFIG,
    GEOLOGICAL_MODEL_CONFIG,
    OVERBURDEN_RANGE,
    SURVEY_CONFIG,
    TARGET_LITHOLOGIES,
)
from geoelectric_ml.dataset_builder import curves_to_dataframe
from geoelectric_ml.forward_modelling import forward_model_schlumberger
from geoelectric_ml.geological_model import (
    GeologicalModel,
    generate_single_model,
    sample_lognormal_resistivity,
    sample_thickness,
)
from geoelectric_ml.multiseed import (
    ALGORITHMS,
    TEST_SIZE,
    build_noise_datasets,
    make_estimator,
)
from geoelectric_ml.preprocessing import split_and_scale

logger = logging.getLogger(__name__)

VARIANTS: tuple[str, ...] = ("baseline", "no_deep", "locked_deep", "random_deep_3")
ABLATION_NOISE_LEVELS: tuple[int, ...] = (0,)
LOCKED_DEEP_RHO: float = float(np.sqrt(BASEMENT_RANGE.rho_min * BASEMENT_RANGE.rho_max))


def generate_ablation_model(
    rng: np.random.Generator, target_lithology: str, variant: str
) -> GeologicalModel:
    """Membangkitkan satu model geologi menurut varian ablasi.

    Parameters
    ----------
    rng : np.random.Generator
    target_lithology : str
        Litologi target (label).
    variant : str
        Salah satu elemen ``VARIANTS``.

    Returns
    -------
    GeologicalModel
    """
    if variant not in VARIANTS:
        raise ValueError(f"Varian tidak dikenal: {variant!r}; pilihan {VARIANTS}")
    if variant == "baseline":
        return generate_single_model(rng, target_lithology)

    rho_over = sample_lognormal_resistivity(rng, OVERBURDEN_RANGE, n_samples=1)[0]
    rho_target = sample_lognormal_resistivity(
        rng, TARGET_LITHOLOGIES[target_lithology], n_samples=1
    )[0]
    resistivities = [rho_over, rho_target]
    labels = [OVERBURDEN_RANGE.name, target_lithology]

    if variant == "locked_deep":
        resistivities.append(LOCKED_DEEP_RHO)
        labels.append("Locked deep half-space")
    elif variant == "random_deep_3":
        others = [n for n in TARGET_LITHOLOGIES if n != target_lithology]
        other = str(rng.choice(others))
        resistivities.append(
            sample_lognormal_resistivity(rng, TARGET_LITHOLOGIES[other], n_samples=1)[0]
        )
        labels.append(f"{other} (non-target layer)")

    n_layers = len(resistivities)
    thicknesses = sample_thickness(rng, GEOLOGICAL_MODEL_CONFIG, n_samples=n_layers - 1)
    return GeologicalModel(
        resistivities=np.array(resistivities, dtype=np.float64),
        thicknesses=np.array(thicknesses, dtype=np.float64),
        layer_labels=labels,
        target_lithology=target_lithology,
        n_layers=n_layers,
    )


def generate_variant_dataframe(
    seed: int,
    variant: str,
    n_samples_per_class: int = DATASET_CONFIG.n_samples_per_class,
) -> pd.DataFrame:
    """Dataset baseline (noise 0%) untuk satu seed dan satu varian ablasi.

    Prosedur seed identik dengan ``multiseed.generate_baseline_dataframe``
    (``SeedSequence(seed).spawn(n_kelas)``), sehingga varian ``baseline``
    mereproduksi dataset multi-seed bit-per-bit.
    """
    names = DATASET_CONFIG.class_names
    children = np.random.SeedSequence(seed).spawn(len(names))
    curves = []
    for name, child in zip(names, children):
        rng = np.random.default_rng(child)
        for _ in range(n_samples_per_class):
            model = generate_ablation_model(rng, name, variant)
            curves.append(forward_model_schlumberger(model, SURVEY_CONFIG))
    return curves_to_dataframe(curves)


def confusion_rate(cm: np.ndarray, classes: list[str], true_class: str, pred_class: str) -> float:
    """Proporsi sampel ``true_class`` yang diprediksi ``pred_class`` (baris-ternormalisasi)."""
    i, j = classes.index(true_class), classes.index(pred_class)
    row = cm[i].sum()
    return float(cm[i, j] / row) if row else float("nan")


def top_confused_pair(cm: np.ndarray, classes: list[str]) -> tuple[str, str, int]:
    """Pasangan (benar, prediksi) off-diagonal dengan jumlah terbesar."""
    off = cm.copy()
    np.fill_diagonal(off, -1)
    i, j = np.unravel_index(np.argmax(off), off.shape)
    return classes[i], classes[j], int(off[i, j])


def run_ablation_seed(
    seed: int,
    best_params: dict[tuple[str, str], dict[str, Any]],
    variants: tuple[str, ...] = VARIANTS,
    noise_levels: tuple[int, ...] = ABLATION_NOISE_LEVELS,
    algorithms: tuple[str, ...] = ALGORITHMS,
) -> pd.DataFrame:
    """Menjalankan seluruh varian x noise x algoritma untuk satu seed.

    Returns
    -------
    pd.DataFrame
        Satu baris per (seed, variant, noise, algorithm) dengan accuracy,
        F1-macro, MCC, kappa, recall per kelas, laju Andesite->Granite,
        Granite->Andesite, dan pasangan salah-klasifikasi terbesar.
    """
    t0 = time.time()
    class_names = list(DATASET_CONFIG.class_names)
    rows: list[dict[str, Any]] = []
    for variant in variants:
        baseline = generate_variant_dataframe(seed, variant)
        datasets = build_noise_datasets(baseline, seed, noise_levels)
        for lvl in noise_levels:
            prep = split_and_scale(
                datasets[lvl], label_column="Lithology", test_size=TEST_SIZE, random_state=seed
            )
            classes = list(prep.class_names)
            for algo in algorithms:
                est = make_estimator(algo, best_params[(f"noise{lvl}", algo)], seed)
                est.fit(prep.X_train_scaled, prep.y_train)
                pred = np.asarray(est.predict(prep.X_test_scaled)).ravel()
                y = np.asarray(prep.y_test)
                cm = confusion_matrix(y, pred, labels=np.arange(len(classes)))
                tp = top_confused_pair(cm, classes)
                row: dict[str, Any] = {
                    "seed": seed, "variant": variant, "noise": lvl, "algorithm": algo,
                    "accuracy": accuracy_score(y, pred),
                    "f1_macro": f1_score(y, pred, average="macro"),
                    "mcc": matthews_corrcoef(y, pred),
                    "kappa": cohen_kappa_score(y, pred),
                    "andesite_to_granite": confusion_rate(cm, classes, "Andesite", "Granite"),
                    "granite_to_andesite": confusion_rate(cm, classes, "Granite", "Andesite"),
                    "top_pair": f"{tp[0]}->{tp[1]}", "top_pair_count": tp[2],
                }
                for k, c in enumerate(classes):
                    row[f"recall_{c}"] = float(cm[k, k] / cm[k].sum())
                rows.append(row)
    logger.info("Ablasi seed %d selesai dalam %.1f detik", seed, time.time() - t0)
    return pd.DataFrame(rows)


def run_ablation_seed_with_checkpoint(
    seed: int,
    best_params: dict[tuple[str, str], dict[str, Any]],
    checkpoint_dir: str | Path,
    noise_levels: tuple[int, ...] = ABLATION_NOISE_LEVELS,
) -> pd.DataFrame:
    """Seperti ``run_ablation_seed`` namun melewati seed yang sudah punya checkpoint CSV.

    Parameters
    ----------
    noise_levels : tuple[int, ...]
        Level noise (%) yang dijalankan. Default ``(0,)`` mereproduksi ablasi utama;
        ``(5, 10, 20)`` dipakai pada ablasi ketahanan terhadap noise (berkas dan
        folder keluaran dipisahkan oleh pemanggil).
    """
    ckpt = Path(checkpoint_dir) / f"ablation_seed{seed}.csv"
    if ckpt.exists():
        return pd.read_csv(ckpt)
    df = run_ablation_seed(seed, best_params, noise_levels=noise_levels)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ckpt, index=False)
    return df
