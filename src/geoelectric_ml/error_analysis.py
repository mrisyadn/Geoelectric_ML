"""
error_analysis.py
=================

Analisis galat pasca-hoc (post-hoc) untuk menjelaskan sumber kesalahan klasifikasi
dan menguji kekokohan kesimpulan SHAP terhadap struktur generator data (Notebook 9).

Tujuan ilmiah
-------------
1. Mengukur tumpang tindih DISTRIBUSI resistivitas lapisan target antar pasangan
   litologi (koefisien tumpang tindih / OVL), bukan sekadar tumpang tindih RENTANG.
2. Menguji hipotesis bahwa kesalahan dominan ("Andesite -> Granite") berasal dari
   lapisan dalam yang dibangkitkan acak (variabel pengganggu / nuisance), bukan dari
   tumpang tindih resistivitas lapisan target: laju salah-prediksi dikelompokkan
   menurut litologi lapisan ke-3.
3. Menguji apakah dominasi titik AB/2 besar (SHAP) bertahan pada setiap jumlah
   lapisan (2, 3, 4) menggunakan permutation importance.

Asumsi dan keterbatasan
-----------------------
- Analisis eksploratori pasca-hoc, satu seed (42), dataset noise 0%, Random Forest
  dengan hiperparameter hasil tuning Notebook 5. Bukan uji hipotesis terkoreksi.
- Prediksi out-of-fold (CV 5-fold) dipakai agar setiap sampel mendapat prediksi dari
  model yang tidak melihatnya; tetap berlaku keterbatasan "soft leakage" (Bab 4.4).
- OVL dihitung pada histogram log10(rho) dengan lebar bin tetap; hasil bergantung pada
  lebar bin (diuji sensitivitas pada 0,025 dan 0,05 dekade).

Kompleksitas
------------
O(K * T_fit) untuk prediksi out-of-fold dan O(R * F * N) untuk permutation importance
(R pengulangan, F fitur, N sampel uji).
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.preprocessing import StandardScaler


def pairwise_overlap_coefficient(
    log_resistivity: pd.DataFrame,
    classes: list[str],
    label_col: str = "label",
    value_col: str = "log_rho",
    bin_width: float = 0.025,
    lo: float = 0.0,
    hi: float = 5.0,
) -> pd.DataFrame:
    """Koefisien tumpang tindih OVL = sum_i min(p_i, q_i) antar pasangan kelas.

    OVL = 0 berarti distribusi terpisah sempurna; OVL = 1 berarti identik.
    Akurasi Bayes dua-kelas (prior sama) = 0,5 + 0,25 * sum|p_i - q_i|
    (disajikan sebagai `bayes_pair_accuracy`).

    Returns
    -------
    pd.DataFrame
        Kolom: class_a, class_b, ovl, bayes_pair_accuracy.
    """
    bins = np.arange(lo, hi + bin_width / 2, bin_width)
    hist = {}
    for c in classes:
        v = log_resistivity.loc[log_resistivity[label_col] == c, value_col].to_numpy()
        h, _ = np.histogram(v, bins=bins)
        hist[c] = h / h.sum()
    rows = []
    for a, b in combinations(classes, 2):
        ovl = float(np.minimum(hist[a], hist[b]).sum())
        bayes = 0.5 + 0.25 * float(np.abs(hist[a] - hist[b]).sum())
        rows.append({"class_a": a, "class_b": b, "ovl": ovl, "bayes_pair_accuracy": bayes})
    return pd.DataFrame(rows)


def out_of_fold_predictions(
    estimator, X: np.ndarray, y: np.ndarray, n_splits: int = 5, seed: int = 0, n_jobs: int = 1
) -> np.ndarray:
    """Prediksi out-of-fold (stratified K-fold) pada data yang sudah di-scale."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return cross_val_predict(estimator, X, y, cv=cv, n_jobs=n_jobs)


def rate_by_group(
    meta: pd.DataFrame, true_class: str, predicted_class: str, group_col: str
) -> pd.DataFrame:
    """Laju salah-prediksi true_class -> predicted_class per kelompok `group_col`.

    `meta` harus memuat kolom `y` (label benar), `pred`, dan `group_col`.

    Returns
    -------
    pd.DataFrame
        Kolom: group, n, rate.
    """
    sub = meta[meta["y"] == true_class]
    rows = [
        {"group": k, "n": len(g), "rate": float((g["pred"] == predicted_class).mean())}
        for k, g in sub.groupby(group_col)
    ]
    return pd.DataFrame(rows)


def permutation_importance_by_subset(
    estimator_factory,
    df_features: pd.DataFrame,
    labels: np.ndarray,
    subset_mask: np.ndarray,
    n_repeats: int = 10,
    seed: int = 0,
    n_jobs: int = 1,
) -> pd.Series:
    """Permutation importance (penurunan F1-macro) pada satu subset data.

    Split 80/20 stratified (random_state=42), scaler di-fit pada train subset saja.

    Returns
    -------
    pd.Series
        Importance per fitur (indeks = nama kolom), terurut menurun.
    """
    X = df_features.loc[subset_mask].to_numpy()
    y = labels[subset_mask]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    sc = StandardScaler().fit(Xtr)
    est = estimator_factory().fit(sc.transform(Xtr), ytr)
    r = permutation_importance(
        est, sc.transform(Xte), yte, scoring="f1_macro", n_repeats=n_repeats,
        random_state=seed, n_jobs=n_jobs,
    )
    return pd.Series(r.importances_mean, index=df_features.columns).sort_values(ascending=False)
