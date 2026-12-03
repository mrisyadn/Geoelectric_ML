"""
ml_training.py
================

Modul definisi model, search space hyperparameter, dan wrapper training untuk
enam algoritma Machine Learning yang dibandingkan pada penelitian ini.

Dasar Teori: Pemilihan Algoritma
------------------------------------
Enam algoritma dipilih untuk merepresentasikan SPEKTRUM pendekatan Machine
Learning yang relevan untuk klasifikasi data tabular/sinyal (kurva ρa):

1. **Decision Tree** -- baseline interpretable, model tunggal berbasis
   rule-based splitting. Digunakan sebagai lower-bound baseline karena rentan
   overfitting tanpa ensemble (Breiman, 2001 mengacu pada masalah high
   variance pohon tunggal).
2. **Random Forest** -- ensemble bagging dari banyak Decision Tree (Breiman,
   2001, "Random Forests", Machine Learning, 45(1), 5-32). Mengurangi
   variance melalui averaging, robust terhadap overfitting, tidak sensitif
   scaling.
3. **SVM (Support Vector Machine, kernel RBF)** -- satu-satunya model
   berbasis kernel/jarak pada penelitian ini, sensitif terhadap scaling
   (karenanya StandardScaler pada Notebook 4 penting khususnya untuk model
   ini). Baik untuk decision boundary non-linear kompleks (Cortes & Vapnik,
   1995, "Support-Vector Networks", Machine Learning, 20(3), 273-297).
4. **XGBoost** -- gradient boosting dengan regularisasi eksplisit (Chen &
   Guestrin, 2016, "XGBoost: A Scalable Tree Boosting System", KDD).
5. **LightGBM** -- gradient boosting dengan leaf-wise growth (bukan
   level-wise), lebih cepat pada dataset besar (Ke et al., 2017, "LightGBM:
   A Highly Efficient Gradient Boosting Decision Tree", NeurIPS).
6. **CatBoost** -- gradient boosting dengan ordered boosting untuk mengurangi
   target leakage pada proses training itu sendiri (Prokhorenkova et al.,
   2018, "CatBoost: unbiased boosting with categorical features", NeurIPS).

Ketiga algoritma boosting (XGBoost, LightGBM, CatBoost) dipilih bersama
(bukan hanya satu) karena masing-masing punya filosofi optimasi berbeda
(regularized boosting vs leaf-wise vs ordered boosting) -- perbandingan
ketiganya adalah bagian dari novelty penelitian (bukan sekadar redundansi),
karena performa relatif mereka pada data geofisika sintetik belum banyak
didokumentasikan dalam literatur SINTA/Q1 yang ada.

Strategi Hyperparameter Tuning
----------------------------------
`RandomizedSearchCV` dipilih (bukan `GridSearchCV`) karena search space
kombinatorial penuh untuk 6 algoritma x hyperparameter masing-masing akan
sangat mahal secara komputasi; RandomizedSearchCV memberikan eksplorasi yang
cukup representatif dengan biaya komputasi jauh lebih rendah (Bergstra &
Bengio, 2012, "Random Search for Hyper-Parameter Optimization", JMLR,
menunjukkan random search seringkali sama efektifnya dengan grid search untuk
budget komputasi yang sama).

Parameter default penelitian ini: `n_iter=15`, `cv=3` -- dipilih berdasarkan
estimasi waktu komputasi empiris (lihat catatan pengembangan Notebook 5) agar
seluruh 6 algoritma x 5 dataset (4 per-level noise + 1 gabungan) dapat
diselesaikan dalam waktu wajar (~1 jam) pada CPU standar Google Colab, sambil
tetap memberikan eksplorasi hyperparameter yang bermakna. Ini adalah TRADE-OFF
EKSPLISIT antara kedalaman tuning dan kelayakan komputasi -- dilaporkan jujur
sebagai keterbatasan pada Methods, BUKAN diklaim sebagai tuning yang exhaustive.

Keputusan Desain: CPU-Only untuk Seluruh Algoritma
-------------------------------------------------------
Meskipun XGBoost, LightGBM, dan CatBoost mendukung GPU acceleration secara
resmi, penelitian ini menggunakan **CPU untuk seluruh 6 algoritma**
(termasuk 3 algoritma boosting tersebut), dengan pertimbangan:

1. **Fair comparison untuk metrik Training Time**: salah satu metrik evaluasi
   wajib penelitian ini (lihat Notebook 6) adalah waktu training. Jika 3
   algoritma boosting berjalan GPU-accelerated sementara Decision Tree/
   Random Forest/SVM (yang tidak memiliki backend GPU pada scikit-learn)
   tetap CPU, perbandingan training time menjadi TIDAK apple-to-apple --
   perbedaan waktu akan mencerminkan perbedaan hardware, bukan semata-mata
   perbedaan efisiensi algoritmik.
2. **Reproducibility penuh**: implementasi GPU pada library boosting dapat
   menghasilkan hasil yang SEDIKIT BERBEDA dari versi CPU untuk seed yang
   sama, akibat urutan operasi floating-point paralel yang berbeda pada GPU
   (non-determinism level bit). CPU-only menjamin siapa pun yang menjalankan
   ulang notebook ini (dengan atau tanpa akses GPU) akan mendapatkan hasil
   yang identik.
3. **Portabilitas**: Google Colab tier gratis tidak selalu menyediakan GPU;
   CPU-only menjamin notebook dapat dijalankan ulang oleh siapa pun tanpa
   bergantung pada ketersediaan resource GPU.

Trade-off yang diterima: total waktu komputasi lebih lama dibanding jika
boosting algorithms di-GPU-accelerate. Untuk mengelola hal ini, Notebook 5
mengimplementasikan **sistem checkpoint per algoritma** (lihat Bagian 5) --
hasil setiap algoritma disimpan segera setelah training selesai, sehingga
proses dapat dihentikan dan dilanjutkan tanpa mengulang algoritma yang sudah
selesai (penting mengingat batas waktu sesi Google Colab).

Keterbatasan
------------
1. `n_iter=15, cv=3` adalah kompromi computational budget; hyperparameter
   optimal yang ditemukan mungkin bukan optimum global untuk tiap algoritma.
2. Search space hyperparameter didefinisikan berdasarkan rentang yang umum
   direkomendasikan pada literatur/dokumentasi resmi masing-masing library,
   bukan hasil meta-optimization independen.
3. Seluruh algoritma menggunakan random_state yang sama untuk reproducibility,
   namun performa relatif dapat bervariasi dengan seed lain (variasi seed
   tidak dieksplorasi pada penelitian ini -- pengembangan lanjutan yang
   mungkin: multiple-seed repetition untuk uji signifikansi statistik).
4. CPU-only berarti waktu training total lebih lama dibanding jika boosting
   algorithms di-GPU-accelerate -- trade-off yang diterima demi fair
   comparison dan reproducibility (lihat penjelasan di atas).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from scipy.stats import randint, uniform, loguniform

logger = logging.getLogger(__name__)


@dataclass
class TrainedModelResult:
    """Kontainer hasil training satu algoritma pada satu dataset.

    Attributes
    ----------
    algorithm_name : str
        Nama algoritma (mis. "RandomForest").
    best_estimator : Any
        Model dengan hyperparameter terbaik (hasil `RandomizedSearchCV.best_estimator_`).
    best_params : dict
        Hyperparameter terbaik yang ditemukan.
    best_cv_score : float
        Skor cross-validation terbaik pada training set (rata-rata across fold).
    training_time_seconds : float
        Total waktu yang dibutuhkan RandomizedSearchCV (fit seluruh kandidat).
    cv_results : dict
        Hasil lengkap `RandomizedSearchCV.cv_results_` untuk analisis lebih
        lanjut (mis. learning curve, Notebook 6).
    device_used : str
        Selalu "CPU" pada penelitian ini (lihat "Keputusan Desain: CPU-Only"
        pada docstring modul). Field ini dipertahankan secara eksplisit
        (bukan diasumsikan implisit) agar transparan dan tercatat langsung
        pada tabel hasil (Notebook 6), sesuai praktik pelaporan yang jujur.
    """

    algorithm_name: str
    best_estimator: Any
    best_params: dict
    best_cv_score: float
    training_time_seconds: float
    cv_results: dict = field(repr=False)
    device_used: str = "CPU"


def get_model_search_spaces(random_state: int) -> dict[str, tuple[Any, dict]]:
    """Mendefinisikan model dan search space hyperparameter untuk keenam algoritma.

    Seluruh model dikonfigurasi CPU-only (lihat "Keputusan Desain: CPU-Only"
    pada docstring modul untuk justifikasi lengkap: fair comparison metrik
    Training Time dan reproducibility penuh lintas environment).

    Parameters
    ----------
    random_state : int
        Seed untuk reproducibility seluruh model (GLOBAL_RANDOM_SEED).

    Returns
    -------
    dict[str, tuple[estimator, param_distributions]]
        Dictionary nama_algoritma -> (model instance, search space dict),
        siap digunakan sebagai input `RandomizedSearchCV`.

    Dasar Ilmiah Pemilihan Range Hyperparameter
    -----------------------------------------------
    - Decision Tree: `max_depth` dibatasi (3-20) untuk mencegah overfitting
      ekstrem; `min_samples_split`/`min_samples_leaf` mengontrol kompleksitas.
    - Random Forest: `n_estimators` (100-400) rentang umum yang menyeimbangkan
      performa vs waktu komputasi; `max_features` mengikuti rekomendasi
      Breiman (2001) untuk klasifikasi (sqrt atau log2 dari total fitur).
    - SVM: `C` (regularisasi) dan `gamma` (kernel coefficient) di-search pada
      skala LOGARITMIK (bukan linear) sesuai rekomendasi standar (Hsu, Chang,
      & Lin, 2003) karena kedua parameter ini secara teori beroperasi pada
      skala multiplikatif, bukan aditif.
    - XGBoost/LightGBM/CatBoost: `learning_rate` di-search pada skala log
      (0.01-0.3), `n_estimators` dan `max_depth` pada rentang umum yang
      direkomendasikan dokumentasi resmi masing-masing library untuk dataset
      berukuran ribuan-puluhan ribu sampel.
    """
    import xgboost as xgb
    import lightgbm as lgb
    from catboost import CatBoostClassifier

    search_spaces = {
        "DecisionTree": (
            DecisionTreeClassifier(random_state=random_state),
            {
                "max_depth": randint(3, 21),
                "min_samples_split": randint(2, 21),
                "min_samples_leaf": randint(1, 11),
                "criterion": ["gini", "entropy"],
            },
        ),
        "RandomForest": (
            RandomForestClassifier(random_state=random_state, n_jobs=-1),
            {
                "n_estimators": randint(100, 401),
                "max_depth": randint(5, 31),
                "min_samples_split": randint(2, 21),
                "max_features": ["sqrt", "log2"],
            },
        ),
        "SVM": (
            SVC(kernel="rbf", random_state=random_state),
            {
                "C": loguniform(1e-2, 1e2),
                "gamma": loguniform(1e-3, 1e1),
            },
        ),
        "XGBoost": (
            xgb.XGBClassifier(
                random_state=random_state, n_jobs=-1, verbosity=0,
                eval_metric="mlogloss",
            ),
            {
                "n_estimators": randint(100, 401),
                "max_depth": randint(3, 11),
                "learning_rate": loguniform(1e-2, 3e-1),
                "subsample": uniform(loc=0.7, scale=0.3),
            },
        ),
        "LightGBM": (
            lgb.LGBMClassifier(random_state=random_state, n_jobs=-1, verbosity=-1),
            {
                "n_estimators": randint(100, 401),
                "max_depth": randint(3, 15),
                "learning_rate": loguniform(1e-2, 3e-1),
                "num_leaves": randint(15, 128),
            },
        ),
        "CatBoost": (
            CatBoostClassifier(random_state=random_state, verbose=0),
            {
                "iterations": randint(100, 401),
                "depth": randint(3, 11),
                "learning_rate": loguniform(1e-2, 3e-1),
            },
        ),
    }

    return search_spaces


def train_single_model(
    algorithm_name: str,
    model: Any,
    param_distributions: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_iter: int,
    cv: int,
    random_state: int,
    n_jobs: int = -1,
) -> TrainedModelResult:
    """Melatih satu algoritma menggunakan RandomizedSearchCV.

    Parameters
    ----------
    algorithm_name : str
        Nama algoritma untuk logging/pelaporan.
    model : estimator
        Instance model scikit-learn-compatible.
    param_distributions : dict
        Search space hyperparameter.
    X_train, y_train : np.ndarray
        Data training (SUDAH di-scale, hasil Notebook 4 -- fungsi ini TIDAK
        melakukan scaling apa pun, murni training).
    n_iter : int
        Jumlah kombinasi hyperparameter yang dicoba (RandomizedSearchCV).
    cv : int
        Jumlah fold cross-validation.
    random_state : int
        Seed untuk reproducibility RandomizedSearchCV.
    n_jobs : int, default -1
        Jumlah core paralel (-1 = seluruh core tersedia).

    Returns
    -------
    TrainedModelResult
        Kontainer hasil training lengkap dengan waktu eksekusi.

    Kompleksitas
    ------------
    O(n_iter * cv) kali kompleksitas fit tunggal algoritma yang bersangkutan.
    """
    start_time = time.time()

    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_distributions,
        n_iter=n_iter,
        cv=cv,
        scoring="f1_macro",  # macro F1 -- sesuai untuk multi-class balanced dataset
        random_state=random_state,
        n_jobs=n_jobs,
        refit=True,
    )
    search.fit(X_train, y_train)

    elapsed = time.time() - start_time

    logger.info(
        f"{algorithm_name}: training selesai dalam {elapsed:.1f}s, "
        f"best CV F1-macro = {search.best_score_:.4f}"
    )

    return TrainedModelResult(
        algorithm_name=algorithm_name,
        best_estimator=search.best_estimator_,
        best_params=search.best_params_,
        best_cv_score=search.best_score_,
        training_time_seconds=elapsed,
        cv_results=search.cv_results_,
    )


# =============================================================================
# Sistem Checkpoint per Algoritma
# =============================================================================
#
# Rasional
# --------
# Total waktu training untuk 6 algoritma x 5 dataset (4 per-level noise + 1
# gabungan) dapat mencapai lebih dari satu jam pada CPU standar (lihat catatan
# estimasi empiris pada Notebook 5). Google Colab session dapat terputus akibat
# idle timeout atau keterbatasan sesi gratis. Sistem checkpoint berikut
# menyimpan HASIL SETIAP KOMBINASI (dataset, algoritma) segera setelah training
# selesai, sehingga:
# 1. Jika sesi terputus, proses dapat dilanjutkan tanpa mengulang kombinasi
#    yang sudah selesai (signifikan menghemat waktu).
# 2. Notebook 5 dapat dijalankan ulang idempotently -- menjalankan ulang sel
#    yang sama tidak akan melatih ulang kombinasi yang checkpoint-nya sudah ada.


def get_checkpoint_path(checkpoint_dir: str, dataset_name: str, algorithm_name: str) -> str:
    """Menghasilkan path file checkpoint yang konsisten untuk satu kombinasi
    (dataset, algoritma).

    Parameters
    ----------
    checkpoint_dir : str
        Direktori tempat checkpoint disimpan (mis. "data/processed/checkpoints").
    dataset_name : str
        Nama dataset (mis. "noise0", "noise5", "combined").
    algorithm_name : str
        Nama algoritma (mis. "RandomForest").

    Returns
    -------
    str
        Path file checkpoint, format: "{checkpoint_dir}/{dataset_name}_{algorithm_name}.pkl"
    """
    import os

    return os.path.join(checkpoint_dir, f"{dataset_name}_{algorithm_name}.pkl")


def checkpoint_exists(checkpoint_dir: str, dataset_name: str, algorithm_name: str) -> bool:
    """Memeriksa apakah checkpoint untuk kombinasi (dataset, algoritma) tertentu
    sudah ada (training sudah pernah selesai sebelumnya)."""
    import os

    return os.path.exists(get_checkpoint_path(checkpoint_dir, dataset_name, algorithm_name))


def save_checkpoint(
    result: TrainedModelResult, checkpoint_dir: str, dataset_name: str
) -> str:
    """Menyimpan hasil training satu algoritma sebagai checkpoint pickle.

    Parameters
    ----------
    result : TrainedModelResult
        Hasil training yang akan disimpan.
    checkpoint_dir : str
        Direktori checkpoint (akan dibuat jika belum ada).
    dataset_name : str
        Nama dataset (bagian dari nama file checkpoint).

    Returns
    -------
    str
        Path file checkpoint yang disimpan.
    """
    import os
    import pickle

    os.makedirs(checkpoint_dir, exist_ok=True)
    path = get_checkpoint_path(checkpoint_dir, dataset_name, result.algorithm_name)

    with open(path, "wb") as f:
        pickle.dump(result, f)

    logger.info(f"Checkpoint disimpan: {path}")
    return path


def load_checkpoint(
    checkpoint_dir: str, dataset_name: str, algorithm_name: str
) -> TrainedModelResult:
    """Memuat hasil training dari checkpoint yang sudah ada.

    Parameters
    ----------
    checkpoint_dir : str
        Direktori checkpoint.
    dataset_name : str
        Nama dataset.
    algorithm_name : str
        Nama algoritma.

    Returns
    -------
    TrainedModelResult
        Hasil training yang dimuat dari checkpoint.

    Raises
    ------
    FileNotFoundError
        Jika checkpoint tidak ditemukan (gunakan `checkpoint_exists()` untuk
        memeriksa sebelum memanggil fungsi ini).
    """
    import pickle

    path = get_checkpoint_path(checkpoint_dir, dataset_name, algorithm_name)
    with open(path, "rb") as f:
        return pickle.load(f)


def train_with_checkpoint(
    algorithm_name: str,
    model: Any,
    param_distributions: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_iter: int,
    cv: int,
    random_state: int,
    checkpoint_dir: str,
    dataset_name: str,
    n_jobs: int = -1,
    force_retrain: bool = False,
) -> TrainedModelResult:
    """Wrapper `train_single_model()` dengan sistem checkpoint otomatis.

    Jika checkpoint untuk kombinasi (dataset_name, algorithm_name) sudah ada,
    fungsi ini akan MEMUAT checkpoint tersebut tanpa melatih ulang (kecuali
    `force_retrain=True`). Jika belum ada, training dijalankan dan hasilnya
    disimpan sebagai checkpoint baru sebelum dikembalikan.

    Parameters
    ----------
    (sama dengan `train_single_model()`, ditambah:)
    checkpoint_dir : str
        Direktori checkpoint.
    dataset_name : str
        Nama dataset untuk penamaan file checkpoint.
    force_retrain : bool, default False
        Jika True, training tetap dijalankan meski checkpoint sudah ada
        (checkpoint lama akan ditimpa). Berguna jika search space atau
        parameter n_iter/cv diubah dan ingin melatih ulang dari awal.

    Returns
    -------
    TrainedModelResult
        Hasil training (baru atau dari checkpoint).
    """
    if not force_retrain and checkpoint_exists(checkpoint_dir, dataset_name, algorithm_name):
        logger.info(
            f"Checkpoint ditemukan untuk ({dataset_name}, {algorithm_name}) -- "
            f"memuat hasil tanpa melatih ulang."
        )
        return load_checkpoint(checkpoint_dir, dataset_name, algorithm_name)

    result = train_single_model(
        algorithm_name=algorithm_name,
        model=model,
        param_distributions=param_distributions,
        X_train=X_train,
        y_train=y_train,
        n_iter=n_iter,
        cv=cv,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    save_checkpoint(result, checkpoint_dir, dataset_name)
    return result


# =============================================================================
# Pemisahan Model Besar dari Metadata Ringan (untuk distribusi via Git)
# =============================================================================
#
# Rasional
# --------
# Objek `best_estimator` pada beberapa kombinasi (khususnya RandomForest dengan
# n_estimators dan max_depth besar, dilatih pada dataset gabungan 32.000 sampel)
# dapat berukuran ratusan MB setelah di-pickle -- jauh melebihi batas praktis
# GitHub (100 MB/file). Namun, SELURUH metrik yang dibutuhkan untuk evaluasi
# (Notebook 6) -- skor CV, waktu training, hyperparameter terbaik, cv_results
# lengkap -- berukuran ringan (KB, bukan MB) karena tidak menyertakan bobot
# model itu sendiri.
#
# Strategi: pisahkan HASIL setiap kombinasi menjadi dua bagian:
# 1. "Lightweight summary" (SELALU di-commit ke Git): seluruh field
#    TrainedModelResult KECUALI `best_estimator`. Cukup untuk memproduksi
#    seluruh tabel dan figur evaluasi pada Notebook 6.
# 2. "Model bundle" (disimpan terpisah, di-upload ke Google Drive/Zenodo jika
#    berukuran besar): objek `best_estimator` penuh, HANYA diperlukan jika
#    Notebook 7 (Explainable AI/SHAP) memerlukan akses langsung ke model asli
#    untuk komputasi SHAP values pada model tertentu.


LARGE_MODEL_THRESHOLD_MB = 10.0
"""Ambang ukuran (MB) yang digunakan untuk menandai suatu model sebagai
'besar' dan disarankan disimpan terpisah dari repositori Git. Nilai ini
dipilih agar total model < threshold tetap dapat di-commit langsung ke Git
tanpa mendekati limit 100 MB/file GitHub, sambil tetap menyimpan mayoritas
model kecil (Decision Tree, SVM, sebagian besar boosting) langsung di repo
untuk kemudahan akses tanpa dependency eksternal."""


def get_model_size_mb(result: TrainedModelResult, checkpoint_dir: str, dataset_name: str) -> float:
    """Mengembalikan ukuran file checkpoint (MB) untuk kombinasi tertentu.

    Digunakan untuk menentukan apakah suatu model perlu dipisah ke
    penyimpanan eksternal (lihat `LARGE_MODEL_THRESHOLD_MB`).
    """
    import os

    path = get_checkpoint_path(checkpoint_dir, dataset_name, result.algorithm_name)
    if not os.path.exists(path):
        return 0.0
    return os.path.getsize(path) / (1024 * 1024)


def save_lightweight_summary(
    all_results: dict[str, dict[str, TrainedModelResult]], output_path: str
) -> None:
    """Menyimpan RINGKASAN seluruh hasil training (TANPA objek model) sebagai
    satu file ringan, aman untuk di-commit ke Git.

    Setiap `TrainedModelResult` disalin dengan `best_estimator` diganti string
    placeholder `"<MODEL_EXCLUDED_SEE_EXTERNAL_STORAGE>"` -- field lain
    (best_params, best_cv_score, training_time_seconds, cv_results,
    device_used) dipertahankan penuh karena cukup ringan dan diperlukan
    seluruhnya untuk evaluasi pada Notebook 6.

    Parameters
    ----------
    all_results : dict[str, dict[str, TrainedModelResult]]
        Struktur hasil training lengkap: {dataset_name: {algorithm_name: result}}.
    output_path : str
        Path file output (.pkl).
    """
    import pickle
    import copy

    lightweight = {}
    for dataset_name, algo_results in all_results.items():
        lightweight[dataset_name] = {}
        for algo_name, result in algo_results.items():
            result_copy = copy.copy(result)
            result_copy.best_estimator = "<MODEL_EXCLUDED_SEE_EXTERNAL_STORAGE>"
            lightweight[dataset_name][algo_name] = result_copy

    with open(output_path, "wb") as f:
        pickle.dump(lightweight, f)

    logger.info(f"Ringkasan ringan (tanpa model) disimpan ke: {output_path}")


def identify_large_models(
    all_results: dict[str, dict[str, TrainedModelResult]],
    checkpoint_dir: str,
    threshold_mb: float = LARGE_MODEL_THRESHOLD_MB,
) -> list[dict[str, Any]]:
    """Mengidentifikasi kombinasi (dataset, algoritma) dengan ukuran model
    melebihi threshold, yang disarankan disimpan di luar Git.

    Parameters
    ----------
    all_results : dict[str, dict[str, TrainedModelResult]]
        Struktur hasil training lengkap.
    checkpoint_dir : str
        Direktori checkpoint (untuk mengukur ukuran file).
    threshold_mb : float, default LARGE_MODEL_THRESHOLD_MB
        Ambang ukuran (MB).

    Returns
    -------
    list[dict]
        Daftar {"dataset": str, "algorithm": str, "size_mb": float},
        diurutkan dari yang terbesar.
    """
    large_models = []
    for dataset_name, algo_results in all_results.items():
        for algo_name, result in algo_results.items():
            size_mb = get_model_size_mb(result, checkpoint_dir, dataset_name)
            if size_mb >= threshold_mb:
                large_models.append({
                    "dataset": dataset_name,
                    "algorithm": algo_name,
                    "size_mb": round(size_mb, 1),
                })

    return sorted(large_models, key=lambda x: x["size_mb"], reverse=True)
