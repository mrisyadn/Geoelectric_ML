"""
field_transfer.py
=================

Uji transfer kualitatif model dari data sintetik ke data VES lapangan (tanpa label).

Dasar teori
-----------
Data lapangan Ilorin (Nigeria; 85 sounding Schlumberger, AB/2 1-100 m) tidak memiliki
label litologi. Karena itu modul ini TIDAK menghitung akurasi. Yang dihitung:

1. Pergeseran domain (*domain shift*): jarak tetangga terdekat (1-NN) dalam ruang
   log10(rho_a) dari kurva lapangan ke set data sintetik, dibandingkan dengan jarak
   sampel sintetik *held-out* bernoise yang sama. Rasio >> 1 berarti kurva lapangan
   berada di luar sebaran sintetik.
2. Prediksi model dan konsistensi antar algoritma: distribusi kelas prediksi dan
   kesepakatan (agreement) antar enam algoritma. Kesepakatan bukan bukti kebenaran;
   ini hanya ukuran konsistensi tanpa label.
3. Perkiraan noise lapangan dari titik AB/2 yang diukur dua kali (pergantian jarak MN).

Geometri: dataset sintetik dibangkitkan tepat pada 20 nilai AB/2 hasil ukur
(1, 2, 3, 5, 6, 8, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90, 100 m),
sehingga kurva lapangan tidak perlu diinterpolasi.

Input : berkas xlsx data VES (kolom ``Half AB`` dan VESn) dan berkas koordinat.
Output: DataFrame kurva lapangan, dataset sintetik pada geometri lapangan, metrik.
Kompleksitas: O(n_model x n_ab2 x n_filter x n_layer) untuk forward modelling;
O(n_field x n_synth x n_ab2) untuk 1-NN (brute force).

Asumsi dan keterbatasan
-----------------------
- Model 1D berlapis horizontal; heterogenitas lateral di lapangan tidak dimodelkan.
- Rentang resistivitas sintetik mengikuti Telford (batuan segar); batuan dasar lapuk
  tropis dapat berada di luar rentang tersebut.
- Selisih titik tumpang tindih mencakup efek pergantian jarak MN, bukan hanya noise acak,
  sehingga estimasi noise bersifat batas atas kasar.
- Nama kolom ganda di berkas sumber (VES31, VES58) diperlakukan sebagai VES32 dan VES59
  berdasarkan berkas koordinat; ini asumsi yang harus dikonfirmasi terhadap publikasi sumber.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from geoelectric_ml.config import DATASET_CONFIG
from geoelectric_ml.forward_modelling import (
    _GS97_J1_A,
    _GS97_J1_COEFFICIENTS,
    _resistivity_kernel,
)
from geoelectric_ml.geological_model import GeologicalModel, generate_single_model

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FieldVES:
    """Kumpulan sounding lapangan pada grid AB/2 unik.

    Attributes
    ----------
    ab2 : np.ndarray, shape (n_ab2,)
        Nilai AB/2 unik (m), terurut naik.
    rho_a : np.ndarray, shape (n_stations, n_ab2)
        Resistivitas semu (Ohm.m); titik AB/2 ganda dirata-ratakan.
    names : list[str]
        Nama stasiun (VES1..VESn) setelah koreksi nama ganda.
    easting, northing : np.ndarray, shape (n_stations,)
        Koordinat sesuai berkas sumber (satuan "min" apa adanya).
    overlap_log_ratios : np.ndarray
        ln(rho_a pembacaan kedua / pertama) pada seluruh pasangan titik tumpang tindih.
    renamed : dict[str, str]
        Peta nama kolom sumber -> nama terkoreksi.
    """

    ab2: np.ndarray
    rho_a: np.ndarray
    names: list[str]
    easting: np.ndarray
    northing: np.ndarray
    overlap_log_ratios: np.ndarray
    renamed: dict[str, str]


def load_ilorin_ves(ves_xlsx: str | Path, coords_xlsx: str | Path) -> FieldVES:
    """Memuat dan membersihkan data VES Ilorin.

    Parameters
    ----------
    ves_xlsx : str | Path
        Berkas dengan kolom ``Half AB`` dan satu kolom per stasiun.
    coords_xlsx : str | Path
        Berkas koordinat (``VES Number``, ``Easting (min)``, ``Northing (min)``).

    Returns
    -------
    FieldVES

    Raises
    ------
    ValueError
        Jika nama kolom ganda tidak dapat dipetakan satu-satu ke nama koordinat yang hilang,
        atau ada nilai tidak positif / kosong.
    """
    raw = pd.read_excel(ves_xlsx)
    coords = pd.read_excel(coords_xlsx)
    coords["VES Number"] = coords["VES Number"].astype(str)
    station_cols = [c for c in raw.columns if c != "Half AB"]

    # pandas memberi akhiran ".1" pada header ganda; petakan ke nama koordinat yang hilang
    dup_cols = [c for c in station_cols if c.endswith(".1") and c[:-2] in station_cols]
    base_names = {c for c in station_cols if c not in dup_cols}
    missing = [n for n in coords["VES Number"] if n not in base_names]
    if len(dup_cols) != len(missing):
        raise ValueError(f"Kolom ganda {dup_cols} tidak cocok dengan nama hilang {missing}")
    renamed: dict[str, str] = {}
    for col, new in zip(dup_cols, missing):
        # urutan: nama hilang diurutkan menurut kemunculan di berkas koordinat
        renamed[col] = new
    raw = raw.rename(columns=renamed)
    names = [c for c in raw.columns if c != "Half AB"]
    if set(names) != set(coords["VES Number"]):
        raise ValueError("Nama stasiun VES dan koordinat tidak identik setelah koreksi")

    values = raw[names].to_numpy(dtype=float)
    if not np.all(np.isfinite(values)) or np.any(values <= 0):
        raise ValueError("Ada rho_a kosong atau tidak positif")
    ab2_all = raw["Half AB"].to_numpy(dtype=float)

    ratios = [
        np.log(values[i] / values[i - 1])
        for i in range(1, len(ab2_all))
        if ab2_all[i] == ab2_all[i - 1]
    ]
    grouped = pd.DataFrame(values, index=ab2_all).groupby(level=0).mean()
    coords = coords.set_index("VES Number").loc[names]
    return FieldVES(
        ab2=grouped.index.to_numpy(dtype=float),
        rho_a=grouped.to_numpy(dtype=float).T,
        names=names,
        easting=coords["Easting (min)"].to_numpy(dtype=float),
        northing=coords["Northing (min)"].to_numpy(dtype=float),
        overlap_log_ratios=np.concatenate(ratios) if ratios else np.array([]),
        renamed=renamed,
    )


def estimate_overlap_noise(log_ratios: np.ndarray) -> dict[str, float]:
    """Perkiraan noise relatif per pembacaan dari pasangan pembacaan berulang.

    Untuk dua pembacaan independen dengan galat relatif sigma, SD(ln rasio) = sqrt(2) sigma.

    Returns
    -------
    dict
        ``sd_pct`` (SD biasa), ``mad_pct`` (robust), ``frac_gt20`` (porsi |selisih| > 20%).
    """
    sd = float(np.std(log_ratios, ddof=1))
    mad = float(1.4826 * np.median(np.abs(log_ratios - np.median(log_ratios))))
    return {
        "n_pairs": int(len(log_ratios)),
        "sd_pct": 100 * sd / np.sqrt(2),
        "mad_pct": 100 * mad / np.sqrt(2),
        "frac_gt20": float(np.mean(np.abs(np.exp(log_ratios) - 1) > 0.2)),
    }


def forward_at_ab2(model: GeologicalModel, ab2_values: np.ndarray) -> np.ndarray:
    """Forward modelling VES 1D (DLF Guptasarma-Singh) pada nilai AB/2 sembarang.

    Identik dengan ``forward_model_schlumberger`` tetapi grid AB/2 diberikan langsung.
    """
    rho = np.empty(len(ab2_values), dtype=np.float64)
    for idx, r in enumerate(ab2_values):
        lam = np.power(10.0, _GS97_J1_A - np.log10(r))
        kernel = _resistivity_kernel(lam, model.resistivities, model.thicknesses)
        rho[idx] = np.sum(_GS97_J1_COEFFICIENTS * kernel)
    return rho


def generate_synthetic_on_grid(
    seed: int,
    ab2_values: np.ndarray,
    n_samples_per_class: int = DATASET_CONFIG.n_samples_per_class,
) -> pd.DataFrame:
    """Dataset sintetik baseline (noise 0%) pada grid AB/2 yang diberikan.

    Prosedur seed identik dengan ``multiseed.generate_baseline_dataframe``.
    """
    names = DATASET_CONFIG.class_names
    children = np.random.SeedSequence(seed).spawn(len(names))
    rows: list[np.ndarray] = []
    labels: list[str] = []
    for name, child in zip(names, children):
        rng = np.random.default_rng(child)
        for _ in range(n_samples_per_class):
            rows.append(forward_at_ab2(generate_single_model(rng, name), ab2_values))
            labels.append(name)
    df = pd.DataFrame(rows, columns=[f"AB2_{i + 1}" for i in range(len(ab2_values))])
    df["Lithology"] = labels
    return df


def nn_distance_summary(
    synthetic_log: np.ndarray, field_log: np.ndarray, n_holdout: int = 500, seed: int = 42
) -> dict[str, float | np.ndarray]:
    """Jarak 1-NN lapangan -> sintetik vs sintetik *held-out* -> sintetik.

    Parameters
    ----------
    synthetic_log, field_log : np.ndarray
        log10(rho_a); baris = kurva.

    Returns
    -------
    dict
        ``d_synth`` (n_holdout,), ``d_field`` (n_field,), ``ratio_median``, ``frac_above_p95``.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(synthetic_log))
    ho, tr = idx[:n_holdout], idx[n_holdout:]
    nn = NearestNeighbors(n_neighbors=1).fit(synthetic_log[tr])
    d_synth = nn.kneighbors(synthetic_log[ho])[0].ravel()
    d_field = nn.kneighbors(field_log)[0].ravel()
    p95 = float(np.percentile(d_synth, 95))
    return {
        "d_synth": d_synth,
        "d_field": d_field,
        "p95_synth": p95,
        "ratio_median": float(np.median(d_field) / np.median(d_synth)),
        "frac_above_p95": float(np.mean(d_field > p95)),
    }


def majority_vote(labels: np.ndarray, classes: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Suara mayoritas dan jumlah suara pemenang per baris.

    Parameters
    ----------
    labels : np.ndarray of str, shape (n_samples, n_raters)
    classes : list[str]
        Urutan kelas; seri diputus menurut urutan ini (deterministik).

    Returns
    -------
    (winner, n_votes) : arrays of shape (n_samples,)
    """
    counts = np.stack([(labels == c).sum(axis=1) for c in classes], axis=1)
    idx = counts.argmax(axis=1)
    return np.array(classes)[idx], counts.max(axis=1)


def fleiss_kappa(labels: np.ndarray, classes: list[str]) -> float:
    """Kappa Fleiss untuk kesepakatan antar-algoritma (rater) pada label kategorikal.

    kappa = (P_bar - P_e) / (1 - P_e). Nilai 1 = sepakat penuh; 0 = setara kebetulan.
    Ini ukuran konsistensi, BUKAN akurasi.
    """
    n_items, n_raters = labels.shape
    counts = np.stack([(labels == c).sum(axis=1) for c in classes], axis=1).astype(float)
    p_i = (np.sum(counts**2, axis=1) - n_raters) / (n_raters * (n_raters - 1))
    p_bar = float(p_i.mean())
    p_j = counts.sum(axis=0) / (n_items * n_raters)
    p_e = float(np.sum(p_j**2))
    return float("nan") if p_e == 1.0 else (p_bar - p_e) / (1.0 - p_e)
