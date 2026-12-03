"""
preprocessing.py
==================

Modul preprocessing dataset untuk persiapan Machine Learning: train-test split
(stratified) dan standardisasi fitur, dengan penanganan eksplisit terhadap risiko
data leakage.

Dasar Teori: Mencegah Data Leakage pada Preprocessing
---------------------------------------------------------
Data leakage adalah kesalahan metodologis paling umum dan paling merusak validitas
hasil penelitian ML (Kaufman, Rosset, & Perlich, 2012, "Leakage in data mining:
Formulation, detection, and avoidance", ACM Transactions on Knowledge Discovery
from Data, 6(4), 1-21). Pada konteks preprocessing, leakage paling sering terjadi
ketika statistik transformasi (mean, std pada StandardScaler) dihitung dari
SELURUH dataset SEBELUM train-test split dilakukan -- ini menyebabkan informasi
dari test set "bocor" ke proses training secara tidak langsung, karena scaler
yang digunakan untuk mentransformasi training data sudah "melihat" distribusi
test set.

Modul ini menerapkan urutan operasi yang BENAR secara ketat:
1. Train-test split (stratified) dilakukan TERLEBIH DAHULU pada data mentah.
2. StandardScaler di-fit HANYA pada training set (`scaler.fit(X_train)`).
3. Transformasi diterapkan pada training set (`scaler.transform(X_train)`) DAN
   test set (`scaler.transform(X_test)`) menggunakan scaler yang SAMA (parameter
   dari training set, TIDAK di-fit ulang pada test set).

Fungsi `split_and_scale()` pada modul ini secara struktural TIDAK MEMUNGKINKAN
urutan yang salah (fit scaler sebelum split) karena API-nya memaksa split
dilakukan sebagai langkah pertama di dalam fungsi itu sendiri.

Mengapa Stratified Split?
---------------------------
Dataset penelitian ini balanced (2.000 sampel/kelas, lihat Notebook 1 & 3).
Random split TANPA stratifikasi berisiko menghasilkan train/test set yang
sedikit tidak seimbang secara kebetulan (khususnya untuk ukuran sampel per
kelas yang moderat), yang dapat mendistorsi interpretasi metrik evaluasi
per-kelas pada Notebook 6. `train_test_split(..., stratify=y)` menjamin proporsi
kelas pada train dan test set identik dengan proporsi pada dataset asli.

Mengapa StandardScaler Diterapkan pada Semua Algoritma (Bukan Hanya SVM)?
----------------------------------------------------------------------------
Secara teori, model berbasis pohon keputusan (Decision Tree, Random Forest,
XGBoost, LightGBM, CatBoost) TIDAK sensitif terhadap scaling fitur, karena
mekanisme split-nya berbasis threshold per fitur (invariant terhadap transformasi
monotonik seperti standardisasi). SVM, sebaliknya, SANGAT sensitif terhadap
scaling karena berbasis perhitungan jarak/kernel (Hsu, Chang, & Lin, 2003,
"A Practical Guide to Support Vector Classification").

Pada penelitian ini, StandardScaler tetap diterapkan secara SERAGAM pada seluruh
algoritma (bukan hanya SVM) dengan pertimbangan:
1. Konsistensi eksperimen: seluruh algoritma menerima input yang identik,
   menghindari perancu (confounding factor) preprocessing yang berbeda antar
   algoritma saat membandingkan performa.
2. Scaling TIDAK MERUSAK performa model berbasis pohon (invariant secara
   matematis terhadap transformasi linear monotonik per fitur), sehingga
   tidak ada trade-off yang dikorbankan.
3. Konsisten dengan praktik umum studi perbandingan algoritma ML pada domain
   geofisika (lihat referensi perbandingan multi-algoritma serupa).

Parameter
---------
test_size : float, default 0.2
    Proporsi data yang dialokasikan untuk test set (80/20 split).
random_state : int
    Seed untuk reproducibility split (menggunakan GLOBAL_RANDOM_SEED).

Kompleksitas
------------
O(N) untuk split dan O(N*M) untuk scaling (N=jumlah sampel, M=jumlah fitur) --
negligible untuk 10.000 sampel x 20 fitur.

Keterbatasan
------------
1. Split dilakukan secara acak (meski stratified); tidak mempertimbangkan
   potensi korelasi antar sampel yang berasal dari model geologi dengan
   parameter yang mirip (lihat diskusi equivalence zone pada Notebook 1) --
   sampel yang secara kurva sangat mirip berpotensi terpisah ke train dan
   test set berbeda, yang secara teori dapat sedikit menaikkan estimasi
   performa (leakage lunak/soft leakage), namun ini adalah keterbatasan umum
   pada seluruh studi ML dengan sampel yang berpotensi berkorelasi dan bukan
   spesifik terhadap implementasi modul ini.
2. StandardScaler mengasumsikan distribusi fitur mendekati Gaussian untuk
   hasil optimal; fitur AB2_i pada dataset ini mengikuti distribusi log-normal
   (turunan dari resistivitas log-normal, lihat Notebook 1) -- transformasi
   log SEBELUM standardisasi dapat dipertimbangkan sebagai pengembangan
   lanjutan, namun tidak diterapkan di sini agar pipeline tetap sesuai dengan
   representasi fisis langsung dari pengukuran lapangan (ρa mentah).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

logger = logging.getLogger(__name__)


@dataclass
class PreprocessedDataset:
    """Kontainer hasil preprocessing siap pakai untuk training ML.

    Attributes
    ----------
    X_train_scaled : np.ndarray, shape (n_train, n_features)
        Fitur training, sudah di-scale menggunakan scaler yang di-fit HANYA
        pada training set.
    X_test_scaled : np.ndarray, shape (n_test, n_features)
        Fitur test, di-transform menggunakan scaler yang SAMA dari training
        (bukan di-fit ulang).
    y_train : np.ndarray, shape (n_train,)
        Label training, sudah di-encode menjadi integer (0 to n_classes-1).
    y_test : np.ndarray, shape (n_test,)
        Label test, sudah di-encode menggunakan encoder yang SAMA dari training.
    feature_names : list[str]
        Nama kolom fitur asli (AB2_1, AB2_2, ..., AB2_n), untuk keperluan
        interpretasi/SHAP pada Notebook 7.
    class_names : list[str]
        Nama kelas asli urut sesuai integer encoding (class_names[0] = label
        untuk integer 0, dst) -- PENTING untuk decode hasil prediksi kembali
        ke nama litologi pada Notebook 6-7.
    scaler : StandardScaler
        Scaler yang telah di-fit pada training set (disimpan untuk
        transformasi data baru di masa depan jika diperlukan).
    label_encoder : LabelEncoder
        Encoder yang telah di-fit pada training set.
    """

    X_train_scaled: np.ndarray
    X_test_scaled: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    class_names: list[str]
    scaler: StandardScaler
    label_encoder: LabelEncoder


def split_and_scale(
    df: pd.DataFrame,
    label_column: str,
    test_size: float,
    random_state: int,
) -> PreprocessedDataset:
    """Melakukan stratified train-test split dan standardisasi TANPA data leakage.

    Urutan operasi (WAJIB DALAM URUTAN INI, tidak dapat dibalik):
    1. Pisahkan fitur (X) dan label (y) mentah.
    2. Encode label ke integer menggunakan LabelEncoder (fit pada seluruh y,
       KARENA label encoding hanya memetakan nama kelas ke integer -- ini
       BUKAN leakage, karena tidak melibatkan statistik yang dapat "membocorkan"
       informasi distribusi antar sampel, sekadar penamaan ulang kelas yang
       sama untuk train maupun test).
    3. Stratified train-test split pada X (mentah, belum di-scale) dan y
       (sudah di-encode).
    4. Fit StandardScaler HANYA pada X_train.
    5. Transform X_train dan X_test menggunakan scaler dari langkah 4.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset lengkap (fitur + label), hasil Notebook 3.
    label_column : str
        Nama kolom label (mis. "Lithology").
    test_size : float
        Proporsi test set (mis. 0.2 untuk 80/20 split).
    random_state : int
        Seed untuk reproducibility (gunakan GLOBAL_RANDOM_SEED).

    Returns
    -------
    PreprocessedDataset
        Kontainer berisi data siap training, scaler, dan label encoder.

    Kompleksitas
    ------------
    O(N*M) untuk N sampel dan M fitur.
    """
    feature_columns = [col for col in df.columns if col != label_column]
    X_raw = df[feature_columns].to_numpy(dtype=np.float64)
    y_raw = df[label_column].to_numpy()

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y_raw)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw,
        y_encoded,
        test_size=test_size,
        random_state=random_state,
        stratify=y_encoded,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    logger.info(
        f"Split selesai: {len(X_train_raw)} train, {len(X_test_raw)} test "
        f"(test_size={test_size}, random_state={random_state})"
    )

    return PreprocessedDataset(
        X_train_scaled=X_train_scaled,
        X_test_scaled=X_test_scaled,
        y_train=y_train,
        y_test=y_test,
        feature_names=feature_columns,
        class_names=list(label_encoder.classes_),
        scaler=scaler,
        label_encoder=label_encoder,
    )


def verify_stratification(
    y_train: np.ndarray, y_test: np.ndarray, tolerance: float = 0.02
) -> dict[int, dict[str, float]]:
    """Memverifikasi bahwa proporsi kelas pada train dan test set konsisten.

    Parameters
    ----------
    y_train, y_test : np.ndarray
        Label (integer-encoded) hasil split.
    tolerance : float, default 0.02
        Toleransi maksimum selisih proporsi antar train dan test (2%).

    Returns
    -------
    dict[int, dict[str, float]]
        Proporsi tiap kelas pada train dan test, keyed by class integer.

    Raises
    ------
    ValueError
        Jika ditemukan kelas dengan selisih proporsi melebihi toleransi
        (indikasi stratifikasi gagal).
    """
    classes = np.unique(np.concatenate([y_train, y_test]))
    report = {}

    for cls in classes:
        train_prop = np.mean(y_train == cls)
        test_prop = np.mean(y_test == cls)
        report[int(cls)] = {"train_proportion": train_prop, "test_proportion": test_prop}

        if abs(train_prop - test_prop) > tolerance:
            raise ValueError(
                f"Stratifikasi GAGAL untuk kelas {cls}: proporsi train={train_prop:.4f}, "
                f"test={test_prop:.4f} (selisih > {tolerance})"
            )

    return report


def verify_no_leakage(
    X_train_scaled: np.ndarray, atol: float = 1e-8
) -> None:
    """Memverifikasi bahwa StandardScaler pada training set menghasilkan
    mean~0 dan std~1 SETELAH scaling (properti dasar StandardScaler yang
    di-fit dengan benar pada data yang ditransformasinya sendiri).

    Ini adalah sanity check tidak langsung terhadap kebenaran urutan
    fit/transform -- jika scaler di-fit pada data yang BUKAN X_train (mis.
    akibat bug fit pada seluruh dataset sebelum split), properti mean~0/std~1
    pada X_train_scaled kemungkinan besar TETAP terpenuhi (karena scaler
    tetap fit pada supersetnya X_train), sehingga tes ini BUKAN pengganti
    review kode manual -- namun tetap berguna sebagai pemeriksaan dasar
    bahwa transformasi scaling diterapkan dengan benar secara matematis.

    Parameters
    ----------
    X_train_scaled : np.ndarray
        Fitur training hasil scaling.
    atol : float, default 1e-8
        Toleransi absolut untuk perbandingan floating point.

    Raises
    ------
    AssertionError
        Jika mean tidak mendekati 0 atau std tidak mendekati 1 per kolom.
    """
    means = X_train_scaled.mean(axis=0)
    stds = X_train_scaled.std(axis=0)

    assert np.allclose(means, 0.0, atol=1e-6), (
        f"Mean X_train_scaled tidak mendekati 0: max deviation = {np.abs(means).max()}"
    )
    assert np.allclose(stds, 1.0, atol=1e-6), (
        f"Std X_train_scaled tidak mendekati 1: max deviation = {np.abs(stds - 1.0).max()}"
    )


def group_split_and_scale(
    df: pd.DataFrame,
    label_column: str,
    group_column: str,
    test_size: float,
    random_state: int,
    exclude_columns: list[str] | None = None,
) -> PreprocessedDataset:
    """Melakukan GROUP-AWARE train-test split dan standardisasi, untuk dataset
    yang mengandung baris-baris berkorelasi (mis. beberapa realisasi noise dari
    model geologi yang sama).

    Mengapa Fungsi Terpisah dari `split_and_scale()`?
    -----------------------------------------------------
    `split_and_scale()` menggunakan `train_test_split` biasa yang memperlakukan
    SETIAP BARIS sebagai independen. Ini VALID untuk dataset per-level-noise
    (Notebook 3-4 utama), karena setiap file (`dataset_noise0.csv`, dst) hanya
    berisi SATU realisasi noise per model geologi -- tidak ada duplikasi baris
    yang berasal dari model geologi yang sama dalam satu file.

    NAMUN, untuk dataset GABUNGAN (`build_combined_noise_dataset()`, yang berisi
    4 realisasi noise dari SETIAP model geologi yang sama), `train_test_split`
    biasa akan menyebabkan GROUP LEAKAGE PARAH: baris-baris dengan `model_id`
    yang sama (berasal dari struktur bumi identik, hanya beda noise) dapat
    terpisah ke train dan test set berbeda, sehingga model "mengintip" struktur
    bumi yang sama persis saat evaluasi -- mencemari validitas hasil evaluasi.

    Fungsi ini menggunakan `sklearn.model_selection.GroupShuffleSplit` dengan
    `groups=df[group_column]`, MENJAMIN seluruh baris dengan `model_id` yang
    sama berakhir pada sisi split yang SAMA (semua train, atau semua test).

    Trade-off: GroupShuffleSplit TIDAK dapat menjamin stratifikasi kelas yang
    presisi (tidak ada `StratifiedGroupShuffleSplit` bawaan yang stabil di
    seluruh versi scikit-learn) -- namun karena dataset asal balanced dan
    jumlah group besar (10.000 model_id), proporsi kelas pada hasil split
    tetap mendekati seimbang secara praktis (diverifikasi eksplisit pada
    Notebook 5, bagian eksperimen tambahan).

    Parameters
    ----------
    df : pd.DataFrame
        Dataset gabungan hasil `build_combined_noise_dataset()`.
    label_column : str
        Nama kolom label (mis. "Lithology").
    group_column : str
        Nama kolom group key (mis. "model_id") -- baris dengan nilai yang
        sama pada kolom ini DIJAMIN berada pada sisi split yang sama.
    test_size : float
        Proporsi test set.
    random_state : int
        Seed untuk reproducibility.
    exclude_columns : list[str], optional
        Kolom tambahan yang harus dikecualikan dari fitur (selain label_column
        dan group_column, yang otomatis dikecualikan). Gunakan untuk
        mengecualikan kolom metadata seperti "noise_level" dari fitur ML.

    Returns
    -------
    PreprocessedDataset
        Kontainer berisi data siap training, scaler, dan label encoder --
        struktur SAMA dengan output `split_and_scale()` agar kompatibel
        dengan pipeline training Notebook 5.

    Kompleksitas
    ------------
    O(N*M) untuk N sampel dan M fitur, sama dengan `split_and_scale()`.
    """
    from sklearn.model_selection import GroupShuffleSplit

    exclude_columns = exclude_columns or []
    non_feature_columns = {label_column, group_column, *exclude_columns}
    feature_columns = [col for col in df.columns if col not in non_feature_columns]

    X_raw = df[feature_columns].to_numpy(dtype=np.float64)
    y_raw = df[label_column].to_numpy()
    groups = df[group_column].to_numpy()

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y_raw)

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(X_raw, y_encoded, groups=groups))

    X_train_raw, X_test_raw = X_raw[train_idx], X_raw[test_idx]
    y_train, y_test = y_encoded[train_idx], y_encoded[test_idx]

    # Verifikasi tidak ada group yang bocor lintas train-test (sanity check
    # struktural, HARUS selalu lolos by construction -- jika gagal, ini bug
    # serius pada GroupShuffleSplit atau data itu sendiri)
    train_groups = set(groups[train_idx])
    test_groups = set(groups[test_idx])
    overlap = train_groups & test_groups
    if overlap:
        raise RuntimeError(
            f"GROUP LEAKAGE TERDETEKSI: {len(overlap)} model_id muncul di "
            f"train DAN test set setelah GroupShuffleSplit -- ini seharusnya "
            f"tidak mungkin terjadi dan mengindikasikan bug serius."
        )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    logger.info(
        f"Group-aware split selesai: {len(X_train_raw)} train, {len(X_test_raw)} test "
        f"({len(train_groups)} train groups, {len(test_groups)} test groups, "
        f"0 overlap -- group leakage tercegah)."
    )

    return PreprocessedDataset(
        X_train_scaled=X_train_scaled,
        X_test_scaled=X_test_scaled,
        y_train=y_train,
        y_test=y_test,
        feature_names=feature_columns,
        class_names=list(label_encoder.classes_),
        scaler=scaler,
        label_encoder=label_encoder,
    )
