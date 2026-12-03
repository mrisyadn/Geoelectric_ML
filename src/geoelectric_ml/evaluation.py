"""
evaluation.py
==============

Modul evaluasi mendalam untuk model klasifikasi litologi: metrik performa
lengkap, confusion matrix, learning curve, dan analisis robustness terhadap
noise.

Dasar Teori: Pemilihan Metrik Evaluasi
-------------------------------------------
Untuk klasifikasi multi-kelas (5 kelas litologi) pada dataset balanced,
accuracy saja TIDAK CUKUP informatif karena tidak mengungkap kesalahan
klasifikasi sistematis pada kelas tertentu (mis. Sand vs Sandstone yang sudah
teridentifikasi overlap resistivitas sejak Notebook 1). Modul ini menghitung:

1. **Accuracy**: proporsi prediksi benar secara keseluruhan -- metrik paling
   umum namun paling rentan menyembunyikan bias per-kelas.
2. **Precision, Recall, F1-score (per-kelas DAN macro-average)**: precision
   mengukur seberapa tepat prediksi kelas tertentu, recall mengukur seberapa
   lengkap kelas tersebut tertangkap, F1 adalah harmonic mean keduanya.
   Macro-average memberi bobot SETARA ke setiap kelas (cocok untuk dataset
   balanced), berbeda dari weighted-average yang bisa menyembunyikan performa
   buruk pada kelas minoritas.
3. **Cohen's Kappa**: mengukur agreement antara prediksi dan label sebenarnya
   yang MEMPERHITUNGKAN agreement karena kebetulan (chance agreement) --
   lebih informatif dibanding accuracy mentah, terutama jika ada sedikit
   imbalance residual pasca-split (Cohen, 1960, "A coefficient of agreement
   for nominal scales", Educational and Psychological Measurement, 20(1), 37-46).
4. **Matthews Correlation Coefficient (MCC)**: dianggap metrik TUNGGAL PALING
   RELIABLE untuk klasifikasi biner maupun multi-kelas karena mempertimbangkan
   seluruh sel confusion matrix secara seimbang (true/false positive/negative
   untuk setiap kelas), tidak terpengaruh class imbalance (Chicco & Jurman,
   2020, "The advantages of the Matthews correlation coefficient (MCC) over
   F1 score and accuracy in binary classification evaluation", BMC Genomics,
   21(1), 6; diperluas untuk multi-kelas melalui generalisasi Gorodkin, 2004).
5. **Confusion Matrix**: visualisasi lengkap pola kesalahan klasifikasi antar
   kelas -- penting untuk mengidentifikasi PASANGAN kelas yang paling sering
   tertukar (hipotesis dari Notebook 1-2: Sand-Sandstone, Andesite-Granite).
6. **Training Time & Inference Time**: metrik efisiensi komputasi, relevan
   untuk aplikasi praktis (mis. survei lapangan real-time).

Evaluasi pada Test Set, Bukan CV Score
-------------------------------------------
Notebook 5 melaporkan skor CV F1-macro (dihitung pada training set, digunakan
untuk pemilihan hyperparameter). Modul ini mengevaluasi `best_estimator` pada
test set yang belum pernah dilihat selama training maupun tuning (`X_test`,
`y_test` dari Notebook 4) -- ini adalah evaluasi yang seharusnya dilaporkan
sebagai hasil utama penelitian, karena skor CV dapat sedikit bias optimistis
akibat digunakan untuk memilih model terbaik (implicit multiple comparison).

Analisis Robustness terhadap Noise
----------------------------------------
Untuk setiap algoritma, degradasi performa terhadap kenaikan level noise
(0% -> 5% -> 10% -> 20%) dihitung sebagai metrik robustness kuantitatif:

    Robustness Score = 1 - (Metric(noise=0%) - Metric(noise=20%)) / Metric(noise=0%)

Nilai mendekati 1.0 menunjukkan algoritma sangat robust (performa hampir
tidak menurun meski noise meningkat); nilai mendekati 0 menunjukkan algoritma
sangat sensitif terhadap noise.

Keterbatasan
------------
1. Evaluasi menggunakan satu test set per level noise (bukan cross-validation
   berulang pada test set) -- estimasi varians performa pada test set tidak
   dihitung secara eksplisit (pengembangan lanjutan: bootstrap confidence
   interval pada metrik test set).
2. Analisis robustness membandingkan model yang dilatih terpisah pada tiap
   level noise (bukan model tunggal yang diuji lintas level) -- konsisten
   dengan desain eksperimen yang telah dinyatakan eksplisit di Notebook 3-5.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    matthews_corrcoef,
    precision_recall_fscore_support,
)

logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """Kontainer hasil evaluasi lengkap satu model pada test set.

    Attributes
    ----------
    dataset_name, algorithm_name : str
        Identitas kombinasi yang dievaluasi.
    accuracy : float
        Accuracy keseluruhan pada test set.
    precision_macro, recall_macro, f1_macro : float
        Metrik macro-average (bobot setara tiap kelas).
    precision_per_class, recall_per_class, f1_per_class : np.ndarray
        Metrik per-kelas, urut sesuai `class_names`.
    cohen_kappa : float
        Cohen's Kappa (agreement dikoreksi chance).
    mcc : float
        Matthews Correlation Coefficient (generalisasi multi-kelas).
    confusion_mat : np.ndarray, shape (n_classes, n_classes)
        Confusion matrix (baris=label sebenarnya, kolom=prediksi).
    inference_time_seconds : float
        Waktu yang dibutuhkan untuk prediksi seluruh test set.
    class_names : list[str]
        Nama kelas, urut sesuai indeks pada confusion matrix.
    """

    dataset_name: str
    algorithm_name: str
    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    precision_per_class: np.ndarray
    recall_per_class: np.ndarray
    f1_per_class: np.ndarray
    cohen_kappa: float
    mcc: float
    confusion_mat: np.ndarray
    inference_time_seconds: float
    class_names: list[str]


def evaluate_model_on_test_set(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: list[str],
    dataset_name: str,
    algorithm_name: str,
) -> EvaluationResult:
    """Menghitung seluruh metrik evaluasi untuk satu model pada test set.

    Parameters
    ----------
    model : estimator
        Model terlatih (`TrainedModelResult.best_estimator`), HARUS objek
        model asli (bukan placeholder string) -- lihat catatan modul
        `ml_training.py::save_lightweight_summary()` soal file ringan yang
        tidak menyertakan objek model.
    X_test, y_test : np.ndarray
        Data test (sudah di-scale, sudah di-encode), dari Notebook 4.
    class_names : list[str]
        Nama kelas asli, urut sesuai integer encoding.
    dataset_name, algorithm_name : str
        Identitas kombinasi untuk pelaporan.

    Returns
    -------
    EvaluationResult
        Seluruh metrik evaluasi lengkap.

    Raises
    ------
    TypeError
        Jika `model` adalah placeholder string (bukan objek model asli) --
        mencegah error yang membingungkan lebih jauh ke bawah stack trace.

    Kompleksitas
    ------------
    O(N) untuk prediksi (N=jumlah sampel test) + O(K^2) untuk confusion
    matrix (K=jumlah kelas, negligible untuk K=5).
    """
    if isinstance(model, str):
        raise TypeError(
            f"Model untuk {dataset_name}/{algorithm_name} adalah placeholder "
            f"string ('{model}'), bukan objek model asli. Ini terjadi jika "
            f"Anda memuat dari 'trained_models_summary.pkl' (file ringan tanpa "
            f"model) -- gunakan 'trained_models_all.pkl' (file lengkap, lokal) "
            f"untuk evaluasi yang memerlukan prediksi pada test set."
        )

    start_time = time.time()
    y_pred = model.predict(X_test)
    inference_time = time.time() - start_time

    accuracy = accuracy_score(y_test, y_pred)
    precision_per_class, recall_per_class, f1_per_class, _ = (
        precision_recall_fscore_support(
            y_test, y_pred, average=None, zero_division=0
        )
    )
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )
    kappa = cohen_kappa_score(y_test, y_pred)
    mcc = matthews_corrcoef(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    return EvaluationResult(
        dataset_name=dataset_name,
        algorithm_name=algorithm_name,
        accuracy=accuracy,
        precision_macro=precision_macro,
        recall_macro=recall_macro,
        f1_macro=f1_macro,
        precision_per_class=precision_per_class,
        recall_per_class=recall_per_class,
        f1_per_class=f1_per_class,
        cohen_kappa=kappa,
        mcc=mcc,
        confusion_mat=cm,
        inference_time_seconds=inference_time,
        class_names=class_names,
    )


def compute_robustness_score(
    metric_at_noise0: float, metric_at_noise20: float
) -> float:
    """Menghitung skor robustness terhadap noise untuk satu algoritma.

    Teori
    -----
    Robustness Score = 1 - (metric_0 - metric_20) / metric_0

    Nilai 1.0 = tidak ada degradasi performa sama sekali dari noise 0% ke 20%.
    Nilai 0.0 = performa turun ke nol pada noise 20% (degradasi total).
    Nilai negatif = performa pada noise 20% justru lebih rendah dari degradasi
    total (kasus yang tidak wajar, mengindikasikan anomali pada training).

    Parameters
    ----------
    metric_at_noise0 : float
        Nilai metrik (mis. F1-macro) pada dataset noise 0%.
    metric_at_noise20 : float
        Nilai metrik pada dataset noise 20%.

    Returns
    -------
    float
        Skor robustness (idealnya di rentang [0, 1], namun tidak dibatasi
        secara matematis).

    Keterbatasan
    ------------
    Metrik ini hanya membandingkan titik ekstrem (0% vs 20%), tidak
    memperhitungkan bentuk kurva degradasi di titik menengah (5%, 10%) --
    dua algoritma dengan robustness score sama dapat memiliki pola degradasi
    yang sangat berbeda (linear vs non-linear). Visualisasi kurva penuh
    (Notebook 6, Bagian analisis robustness) melengkapi keterbatasan ini.
    """
    if metric_at_noise0 == 0:
        return 0.0
    return 1.0 - (metric_at_noise0 - metric_at_noise20) / metric_at_noise0


def identify_most_confused_class_pairs(
    confusion_mat: np.ndarray, class_names: list[str], top_n: int = 3
) -> list[dict]:
    """Mengidentifikasi pasangan kelas yang paling sering tertukar (off-diagonal
    confusion matrix terbesar).

    Parameters
    ----------
    confusion_mat : np.ndarray
        Confusion matrix (baris=label sebenarnya, kolom=prediksi).
    class_names : list[str]
        Nama kelas, urut sesuai indeks confusion matrix.
    top_n : int, default 3
        Jumlah pasangan teratas yang dikembalikan.

    Returns
    -------
    list[dict]
        Daftar {"true_class": str, "predicted_class": str, "count": int},
        diurutkan dari yang paling sering tertukar.
    """
    n_classes = confusion_mat.shape[0]
    pairs = []
    for i in range(n_classes):
        for j in range(n_classes):
            if i != j and confusion_mat[i, j] > 0:
                pairs.append({
                    "true_class": class_names[i],
                    "predicted_class": class_names[j],
                    "count": int(confusion_mat[i, j]),
                })

    return sorted(pairs, key=lambda x: x["count"], reverse=True)[:top_n]
