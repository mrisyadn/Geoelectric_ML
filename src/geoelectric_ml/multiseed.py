"""
multiseed.py
============

Eksperimen multi-seed untuk menguantifikasi variabilitas hasil perbandingan
algoritma ML terhadap seed acak (Notebook 8).

Tujuan ilmiah
-------------
Pipeline utama (Notebook 1-7) dijalankan dengan satu seed global (42). Dengan
satu seed, selisih kecil antar algoritma (mis. F1-macro Random Forest vs
CatBoost: 0,0019) tidak dapat dibedakan dari variabilitas acak. Modul ini
mengulangi *seluruh rantai stokastik* -- pembangkitan model geologi, noise,
split train/test, dan inisialisasi model -- untuk beberapa seed independen,
sehingga uji statistik berpasangan dapat dilakukan.

Desain (keputusan metodologis)
------------------------------
- Hyperparameter TIDAK dituning ulang per seed. Hyperparameter terbaik hasil
  RandomizedSearchCV pada seed 42 (per algoritma x tingkat noise) dipakai
  tetap. Alasan: (a) biaya komputasi (tuning penuh ~90 menit/seed pada 1 core
  CPU); (b) data tiap seed dibangkitkan ULANG (model geologi, noise, dan split
  baru), sehingga tidak ada kebocoran dari data seed 42 ke data uji seed lain;
  (c) bias apa pun akibat tuning pada seed 42 berlaku setara bagi semua
  algoritma. Keterbatasan: perbedaan hasil tidak mencakup variabilitas akibat
  proses tuning itu sendiri.
- Seed ke-s menurunkan SELURUH rantai acak lewat `np.random.SeedSequence(s)`
  dengan prosedur yang identik dengan Notebook 1 dan 3. Untuk s = 42, fungsi di
  sini mereproduksi dataset Notebook 3 secara bit-per-bit (diuji pada
  `test_multiseed.py`).
- Eksperimen utama per-level-noise diulang; dataset gabungan (pooled) tidak
  diulang karena merupakan eksperimen tambahan.

Asumsi dan keterbatasan
-----------------------
- Seed dianggap independen; n seed kecil (<=30) -> gunakan uji non-parametrik.
- Waktu pelatihan di sini adalah waktu `fit` tunggal (tanpa pencarian
  hyperparameter), BUKAN waktu RandomizedSearchCV pada Tabel 11.

Kompleksitas
------------
O(S * L * A * T_fit): S seed, L = 4 level noise, A = 6 algoritma.
"""

from __future__ import annotations

import logging
import pickle
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone

from geoelectric_ml.config import (
    DATASET_CONFIG,
    SURVEY_CONFIG,
)
from geoelectric_ml.dataset_builder import (
    add_multiplicative_gaussian_noise,
    curves_to_dataframe,
    validate_dataset_balance,
)
from geoelectric_ml.evaluation import (
    compute_robustness_score,
    evaluate_model_on_test_set,
)
from geoelectric_ml.forward_modelling import forward_model_schlumberger
from geoelectric_ml.geological_model import generate_single_model
from geoelectric_ml.ml_training import get_model_search_spaces
from geoelectric_ml.preprocessing import split_and_scale

logger = logging.getLogger(__name__)

ALGORITHMS: tuple[str, ...] = (
    "DecisionTree",
    "RandomForest",
    "SVM",
    "XGBoost",
    "LightGBM",
    "CatBoost",
)
NOISE_LEVELS: tuple[int, ...] = (0, 5, 10, 20)
TEST_SIZE: float = 0.2


def generate_baseline_dataframe(
    seed: int,
    n_samples_per_class: int = DATASET_CONFIG.n_samples_per_class,
) -> pd.DataFrame:
    """Membangkitkan dataset baseline (noise 0%) untuk satu seed.

    Mengulang prosedur Notebook 1-2-3 (generasi model -> forward modelling ->
    DataFrame) dengan `SeedSequence(seed).spawn(n_kelas)` per kelas litologi.

    Parameters
    ----------
    seed : int
        Seed master.
    n_samples_per_class : int
        Jumlah model per kelas.

    Returns
    -------
    pd.DataFrame
        Kolom AB2_1..AB2_n dan Lithology, urut per kelas.
    """
    names = DATASET_CONFIG.class_names
    children = np.random.SeedSequence(seed).spawn(len(names))
    curves = []
    for name, child in zip(names, children):
        rng = np.random.default_rng(child)
        for _ in range(n_samples_per_class):
            model = generate_single_model(rng, name)
            curves.append(forward_model_schlumberger(model, SURVEY_CONFIG))
    return curves_to_dataframe(curves)


def build_noise_datasets(
    df_baseline: pd.DataFrame,
    seed: int,
    noise_levels: tuple[int, ...] = NOISE_LEVELS,
) -> dict[int, pd.DataFrame]:
    """Membangkitkan dataset per level noise dari baseline (seperti Notebook 3).

    Child seed di-spawn dari `SeedSequence(seed)` untuk level noise > 0 secara
    berurutan (identik dengan Notebook 3 Bagian 4).

    Returns
    -------
    dict[int, pd.DataFrame]
        Peta level noise (%) -> DataFrame; level 0 adalah baseline.
    """
    positive = [lvl for lvl in noise_levels if lvl > 0]
    children = np.random.SeedSequence(seed).spawn(len(positive))
    out: dict[int, pd.DataFrame] = {0: df_baseline}
    for lvl, child in zip(positive, children):
        rng = np.random.default_rng(child)
        df_noisy, _ = add_multiplicative_gaussian_noise(df_baseline, float(lvl), rng)
        validate_dataset_balance(df_noisy)
        out[lvl] = df_noisy
    return out


def load_best_params(summary_pkl: str | Path) -> dict[tuple[str, str], dict[str, Any]]:
    """Memuat hyperparameter terbaik seed 42 dari `trained_models_summary.pkl`.

    Returns
    -------
    dict[(dataset_name, algorithm), dict]
        mis. ("noise10", "RandomForest") -> {"n_estimators": ..., ...}
    """
    with open(summary_pkl, "rb") as fh:
        summary = pickle.load(fh)
    params: dict[tuple[str, str], dict[str, Any]] = {}
    for dataset_name, per_algo in summary.items():
        for algo, result in per_algo.items():
            params[(dataset_name, algo)] = dict(result.best_params)
    return params


def make_estimator(algorithm: str, params: dict[str, Any], seed: int) -> Any:
    """Membuat estimator CPU-only dengan hyperparameter tetap dan seed tertentu."""
    base, _ = get_model_search_spaces(seed)[algorithm]
    return clone(base).set_params(**params)


def run_seed(
    seed: int,
    best_params: dict[tuple[str, str], dict[str, Any]],
    algorithms: tuple[str, ...] = ALGORITHMS,
    noise_levels: tuple[int, ...] = NOISE_LEVELS,
) -> pd.DataFrame:
    """Menjalankan seluruh algoritma x level noise untuk satu seed.

    Returns
    -------
    pd.DataFrame
        Satu baris per (seed, noise, algoritma) dengan metrik uji dan waktu.
    """
    t0 = time.time()
    baseline = generate_baseline_dataframe(seed)
    datasets = build_noise_datasets(baseline, seed, noise_levels)
    rows = []
    for lvl in noise_levels:
        prep = split_and_scale(
            datasets[lvl], label_column="Lithology", test_size=TEST_SIZE, random_state=seed
        )
        for algo in algorithms:
            est = make_estimator(algo, best_params[(f"noise{lvl}", algo)], seed)
            t_fit = time.time()
            est.fit(prep.X_train_scaled, prep.y_train)
            fit_time = time.time() - t_fit
            ev = evaluate_model_on_test_set(
                est, prep.X_test_scaled, prep.y_test, prep.class_names,
                f"noise{lvl}", algo,
            )
            rows.append(
                {
                    "seed": seed,
                    "noise": lvl,
                    "algorithm": algo,
                    "accuracy": ev.accuracy,
                    "precision_macro": ev.precision_macro,
                    "recall_macro": ev.recall_macro,
                    "f1_macro": ev.f1_macro,
                    "kappa": ev.cohen_kappa,
                    "mcc": ev.mcc,
                    "fit_time_s": fit_time,
                    "inference_time_s": ev.inference_time_seconds,
                }
            )
    logger.info("Seed %d selesai dalam %.1f detik", seed, time.time() - t0)
    return pd.DataFrame(rows)


def run_seed_with_checkpoint(
    seed: int,
    best_params: dict[tuple[str, str], dict[str, Any]],
    checkpoint_dir: str | Path,
) -> pd.DataFrame:
    """Seperti `run_seed` namun melewati seed yang sudah punya checkpoint CSV."""
    ckpt = Path(checkpoint_dir) / f"multiseed_seed{seed}.csv"
    if ckpt.exists():
        logger.info("Checkpoint seed %d ditemukan -> dimuat", seed)
        return pd.read_csv(ckpt)
    df = run_seed(seed, best_params)
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ckpt, index=False)
    return df


def add_robustness(df: pd.DataFrame, metric: str = "f1_macro") -> pd.DataFrame:
    """Menghitung skor robustness per (seed, algoritma) dari metrik pada noise 0 vs 20."""
    rows = []
    for (seed, algo), g in df.groupby(["seed", "algorithm"]):
        m0 = g.loc[g["noise"] == 0, metric].iloc[0]
        m20 = g.loc[g["noise"] == 20, metric].iloc[0]
        rows.append(
            {
                "seed": seed,
                "algorithm": algo,
                "robustness": compute_robustness_score(m0, m20),
                "degradation": m0 - m20,
            }
        )
    return pd.DataFrame(rows)
