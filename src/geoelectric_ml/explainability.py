"""
explainability.py
===================

Modul Explainable AI menggunakan SHAP (SHapley Additive exPlanations) untuk
interpretasi model klasifikasi litologi.

Dasar Teori: SHAP untuk Interpretasi Model
------------------------------------------------
SHAP (Lundberg & Lee, 2017, "A Unified Approach to Interpreting Model
Predictions", NeurIPS) menghitung kontribusi setiap fitur terhadap prediksi
individual berdasarkan teori permainan kooperatif (Shapley values, Shapley
1953). Untuk setiap sampel dan setiap kelas, SHAP value menunjukkan seberapa
besar dan ke arah mana (positif/negatif) suatu fitur (titik AB/2 tertentu)
mendorong prediksi menjauh dari baseline (expected value).

Mengapa SHAP untuk Penelitian Ini?
----------------------------------------
Selain memberikan interpretasi model secara umum, SHAP pada penelitian ini
menjawab pertanyaan praktis yang bernilai langsung bagi geophysicist lapangan:
titik AB/2 mana yang paling informatif untuk membedakan litologi? Jawaban ini
berimplikasi pada optimasi desain survei VES (mis. jika titik AB/2 besar
terbukti jauh lebih informatif dibanding titik kecil, survei dapat
diprioritaskan pada rentang kedalaman investigasi tersebut untuk efisiensi
waktu/biaya lapangan) -- ini adalah bagian dari novelty penelitian yang
disebutkan di awal (lihat dokumen roadmap).

TreeExplainer vs KernelExplainer
--------------------------------------
- **TreeExplainer** (Lundberg et al., 2020, "From local explanations to
  global understanding with explainable AI for trees", Nature Machine
  Intelligence, 2(1), 56-67): eksak dan cepat untuk model tree-based
  (Decision Tree, Random Forest, XGBoost, LightGBM, CatBoost) karena
  memanfaatkan struktur pohon secara langsung -- tidak memerlukan sampling
  atau aproksimasi.
- **KernelExplainer**: model-agnostic (bekerja untuk model apapun, termasuk
  SVM), namun bersifat aproksimasi berbasis sampling/permutasi fitur dan jauh
  lebih lambat dibanding TreeExplainer. Untuk SVM pada penelitian ini,
  digunakan `decision_function` (bukan `predict_proba`) sebagai target
  eksplanasi, karena model SVM tidak dikonfigurasi dengan `probability=True`
  saat training (Notebook 5) -- retraining hanya untuk mengaktifkan
  `predict_proba` akan mengubah hasil training yang sudah divalidasi,
  sehingga `decision_function` dipilih sebagai alternatif yang tidak
  memerlukan retraining.

Strategi Subsampling
--------------------------
Untuk model tree-based, SHAP dihitung pada seluruh test set yang relevan
(negligible secara komputasi, <10 detik untuk 2000 sampel berdasarkan
pengukuran empiris). Untuk SVM (KernelExplainer), SHAP dihitung pada subset
representatif yang lebih kecil (50 sampel, 15 background samples, 50 Monte
Carlo permutasi/sampel -- ~14 detik total berdasarkan pengukuran empiris)
karena KernelExplainer secara signifikan lebih lambat (~0.25-0.6
detik/sampel tergantung parameter) -- computational budget yang dijustifikasi
eksplisit demi kelayakan eksekusi di lingkungan Colab standar, bukan diam-diam
mengurangi cakupan analisis.

Keterbatasan
------------
1. SHAP mengasumsikan independensi fitur untuk perhitungan yang efisien;
   pada praktiknya titik-titik AB/2 yang berdekatan pada kurva VES memiliki
   korelasi tinggi (kurva kontinu) -- SHAP value pada fitur yang berkorelasi
   dapat "berbagi" kontribusi sehingga interpretasi individual fitur perlu
   dilakukan dengan hati-hati (lihat SHAP dependence plot untuk konteks
   tambahan).
2. Subset 100 sampel untuk SVM (dibanding full test set 2000 sampel untuk
   model tree-based) berarti estimasi SHAP untuk SVM memiliki varians lebih
   tinggi -- dilaporkan eksplisit sebagai keterbatasan metodologis pada
   perbandingan lintas algoritma.
"""

from __future__ import annotations

import logging

import numpy as np
import shap

logger = logging.getLogger(__name__)


def compute_shap_values_tree_based(model, X_data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Menghitung SHAP values untuk model tree-based menggunakan TreeExplainer.

    Parameters
    ----------
    model : estimator tree-based
        Model terlatih (Decision Tree, Random Forest, XGBoost, LightGBM,
        atau CatBoost).
    X_data : np.ndarray, shape (n_samples, n_features)
        Data yang akan dijelaskan (biasanya test set, sudah di-scale).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (shap_values, expected_value): shap_values dengan shape
        (n_samples, n_features, n_classes), expected_value dengan shape
        (n_classes,) -- nilai prediksi baseline (rata-rata) per kelas.

    Kompleksitas
    ------------
    O(TL) per sampel, dengan T=jumlah pohon dan L=kedalaman rata-rata --
    linear terhadap ukuran model, eksak (bukan aproksimasi), dan empiris
    terverifikasi <1 menit untuk 2000 sampel pada model dengan ratusan pohon.
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_data)
    expected_value = np.array(explainer.expected_value)
    return shap_values, expected_value


def compute_shap_values_kernel(
    model,
    X_background: np.ndarray,
    X_explain: np.ndarray,
    n_background_samples: int,
    nsamples: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Menghitung SHAP values untuk model non-tree (mis. SVM) menggunakan
    KernelExplainer berbasis `decision_function`.

    Parameters
    ----------
    model : estimator
        Model terlatih dengan method `decision_function` (mis. SVC).
    X_background : np.ndarray
        Data training (sumber untuk sampling background reference).
    X_explain : np.ndarray
        Data yang akan dijelaskan (subset test set).
    n_background_samples : int
        Jumlah sampel background untuk KernelExplainer (umumnya 20-100,
        trade-off akurasi vs kecepatan).
    nsamples : int
        Jumlah permutasi Monte Carlo per sampel yang dijelaskan.
    random_state : int
        Seed untuk reproducibility pemilihan background sample.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        (shap_values, expected_value), struktur sama dengan
        `compute_shap_values_tree_based` untuk konsistensi API.

    Kompleksitas
    ------------
    O(n_explain * nsamples * n_background) -- jauh lebih mahal dibanding
    TreeExplainer; empiris terverifikasi ~0.5-0.6 detik/sampel dengan
    nsamples=100, n_background=20 pada penelitian ini.
    """
    background = shap.sample(X_background, n_background_samples, random_state=random_state)

    explainer = shap.KernelExplainer(model.decision_function, background)
    shap_values = explainer.shap_values(X_explain, nsamples=nsamples, silent=True)
    expected_value = np.array(explainer.expected_value)
    return shap_values, expected_value


def compute_mean_abs_shap_per_feature(
    shap_values: np.ndarray, class_idx: int | None = None
) -> np.ndarray:
    """Menghitung rata-rata |SHAP value| per fitur -- metrik importance global.

    Parameters
    ----------
    shap_values : np.ndarray, shape (n_samples, n_features, n_classes)
        SHAP values dari `compute_shap_values_tree_based` atau
        `compute_shap_values_kernel`.
    class_idx : int, optional
        Jika diberikan, hitung importance HANYA untuk kelas tersebut. Jika
        None, hitung rata-rata lintas semua kelas (importance global).

    Returns
    -------
    np.ndarray, shape (n_features,)
        Rata-rata |SHAP value| per fitur, urut sesuai kolom asli data.

    Teori
    -----
    |SHAP value| (bukan SHAP value bertanda) digunakan karena magnitude
    kontribusi (seberapa besar pengaruh fitur), bukan arahnya (positif/negatif
    terhadap kelas tertentu), yang relevan untuk feature importance global.
    """
    if class_idx is not None:
        return np.abs(shap_values[:, :, class_idx]).mean(axis=0)
    return np.abs(shap_values).mean(axis=(0, 2))


def rank_features_by_importance(
    mean_abs_shap: np.ndarray, feature_names: list[str]
) -> list[tuple[str, float]]:
    """Mengurutkan fitur berdasarkan importance SHAP, dari yang paling penting.

    Parameters
    ----------
    mean_abs_shap : np.ndarray
        Hasil `compute_mean_abs_shap_per_feature()`.
    feature_names : list[str]
        Nama fitur (mis. AB2_1, AB2_2, ..., AB2_20), urut sesuai kolom data.

    Returns
    -------
    list[tuple[str, float]]
        Daftar (nama_fitur, importance), diurutkan menurun.
    """
    paired = list(zip(feature_names, mean_abs_shap))
    return sorted(paired, key=lambda x: x[1], reverse=True)
