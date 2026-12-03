"""
geological_model.py
====================

Modul pembangkit model geologi sintetik multi-lapisan (2-4 lapisan)
untuk keperluan forward modelling VES 1D.

Dasar Teori
-----------
Model bumi 1D untuk VES diasumsikan berupa tumpukan lapisan horizontal,
homogen, isotropik, masing-masing dicirikan oleh resistivitas listrik
(rho, Ohm.m) dan ketebalan (h, meter), dengan lapisan terakhir bersifat
semi-infinite (half-space) (Koefoed, 1979; Telford et al., 1990).

Distribusi Nilai Resistivitas: Mengapa Log-Normal, Bukan Uniform
------------------------------------------------------------------
Resistivitas batuan/tanah secara empiris tersebar mengikuti pola
log-normal, bukan uniform, karena:

1. Resistivitas dipengaruhi secara MULTIPLIKATIF oleh porositas,
   saturasi air, dan salinitas fluida pori (Archie's Law, Archie 1942,
   *Trans. AIME*), bukan aditif. Proses multiplikatif pada variabel
   positif secara alami menghasilkan distribusi log-normal (Limpert,
   Stahel, & Abbt, 2001, "Log-normal Distributions across the
   Sciences", *BioScience*, 51(5), 341-352).
2. Rentang Telford untuk tiap litologi mencakup 1-3 orde magnitude
   (misal Granite: 1e3 - 1e5). Distribusi uniform pada rentang linear
   akan secara tidak proporsional "membanjiri" sampel di ujung atas
   rentang, sementara distribusi log-normal memberikan representasi
   yang lebih seimbang di seluruh orde magnitude - dan ini adalah
   praktik standar dalam studi Monte Carlo geofisika (Kemna, 2000,
   PhD Thesis, Ruhr-University Bochum, tentang parameterisasi
   log-resistivity dalam inversi geolistrik).

Parameterisasi log-normal yang digunakan: untuk rentang [rho_min, rho_max],
kita definisikan ruang log10 dan menarik sampel dari distribusi normal
pada ruang log dengan mean di tengah rentang log dan standar deviasi
sedemikian rupa sehingga ~99.7% massa probabilitas (3 sigma) berada
dalam [log10(rho_min), log10(rho_max)]. Ini menjamin sampel yang
dihasilkan tetap berada dalam rentang fisis Telford (dengan clipping
sebagai pengaman numerik).

Constrained Randomization untuk Menghindari Equivalence Problem
------------------------------------------------------------------
Dalam VES 1D, terdapat fenomena "ekuivalensi" (equivalence) dan
"suppression" (Ghosh, 1971, *Geophysical Prospecting*, 19(2), 192-217;
Koefoed, 1979) di mana kombinasi (rho, h) yang berbeda dapat
menghasilkan kurva apparent resistivity yang praktis tidak dapat
dibedakan - terutama untuk lapisan tipis di antara dua lapisan dengan
kontras resistivitas tinggi. Modul ini TIDAK menghilangkan fenomena
ini (karena merupakan sifat fisis fundamental VES, bukan artefak
implementasi), namun membatasi ketebalan lapisan pada rentang
realistis (2-40 m) relatif terhadap rentang AB/2 survei (1.5-150 m)
agar proporsi sampel yang jatuh pada zona ekuivalensi ekstrem tetap
terkendali dan dapat dilaporkan secara kuantitatif (lihat fungsi
`compute_resistivity_contrast`).

Keterbatasan (Limitations)
----------------------------
1. Model 1D horizontal-layer mengasumsikan tidak ada variasi lateral
   (dip, faulting, heterogenitas lateral) - asumsi standar VES namun
   tidak merepresentasikan kompleksitas geologi 2D/3D riil.
2. Korelasi antar-parameter litologi riil (misal kedalaman muka air
   tanah mempengaruhi rho Clay/Sand secara berkorelasi) tidak
   dimodelkan; setiap lapisan diasumsikan independen.
3. Rentang resistivitas Telford bersifat generik (tidak site-specific);
   variasi regional geologi Indonesia (misal produk vulkanik Kuarter)
   dapat memiliki karakteristik berbeda dan perlu divalidasi dengan
   data lapangan pada penelitian lanjutan.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
from numpy.random import Generator

from .config import (
    BASEMENT_RANGE,
    GEOLOGICAL_MODEL_CONFIG,
    OVERBURDEN_RANGE,
    TARGET_LITHOLOGIES,
    GeologicalModelConfig,
    LithologyResistivityRange,
)

logger = logging.getLogger(__name__)


@dataclass
class GeologicalModel:
    """Representasi satu model geologi sintetik 1D multi-lapisan.

    Attributes
    ----------
    resistivities : np.ndarray, shape (n_layers,)
        Resistivitas tiap lapisan dari permukaan ke bawah (Ohm.m).
    thicknesses : np.ndarray, shape (n_layers - 1,)
        Ketebalan tiap lapisan KECUALI lapisan terakhir, yang
        diasumsikan half-space / semi-infinite (meter).
    layer_labels : list[str]
        Deskripsi litologi/jenis tiap lapisan (untuk traceability,
        bukan seluruhnya menjadi target klasifikasi).
    target_lithology : str
        Label litologi target (lapisan ke-`target_layer_index`),
        INI adalah label yang digunakan untuk supervised learning.
    n_layers : int
        Jumlah total lapisan.
    """

    resistivities: np.ndarray
    thicknesses: np.ndarray
    layer_labels: list[str]
    target_lithology: str
    n_layers: int

    def __post_init__(self) -> None:
        if len(self.resistivities) != self.n_layers:
            raise ValueError("Panjang resistivities harus sama dengan n_layers")
        if len(self.thicknesses) != self.n_layers - 1:
            raise ValueError(
                "Jumlah thicknesses harus n_layers - 1 (lapisan terakhir half-space)"
            )
        if np.any(self.resistivities <= 0):
            raise ValueError("Semua nilai resistivitas harus positif")
        if np.any(self.thicknesses <= 0):
            raise ValueError("Semua nilai ketebalan harus positif")


def sample_lognormal_resistivity(
    rng: Generator,
    resistivity_range: LithologyResistivityRange,
    n_samples: int = 1,
    sigma_coverage: float = 3.0,
) -> np.ndarray:
    """Membangkitkan sampel resistivitas dari distribusi log-normal.

    Teori
    -----
    Sampel ditarik pada ruang log10(rho) menggunakan distribusi normal
    N(mu, sigma^2), dengan:
        mu    = (log10(rho_min) + log10(rho_max)) / 2
        sigma = (log10(rho_max) - log10(rho_min)) / (2 * sigma_coverage)
    sehingga interval [mu - sigma_coverage*sigma, mu + sigma_coverage*sigma]
    bertepatan dengan [log10(rho_min), log10(rho_max)]. Hasil kemudian
    ditransformasi balik: rho = 10^x.

    Parameters
    ----------
    rng : np.random.Generator
        Generator angka acak (harus diinisialisasi dengan seed global
        untuk reproducibility, lihat `config.GLOBAL_RANDOM_SEED`).
    resistivity_range : LithologyResistivityRange
        Rentang resistivitas litologi target.
    n_samples : int, default 1
        Jumlah sampel yang dibangkitkan.
    sigma_coverage : float, default 3.0
        Jumlah standar deviasi yang mencakup rentang [rho_min, rho_max].
        Nilai 3.0 berarti ~99.7% massa probabilitas berada dalam rentang
        Telford; ekor distribusi di luar rentang di-clip (lihat bawah).

    Returns
    -------
    np.ndarray, shape (n_samples,)
        Nilai resistivitas (Ohm.m), dijamin berada dalam
        [rho_min, rho_max] melalui clipping.

    Kompleksitas
    ------------
    O(n_samples) waktu dan memori - operasi vektorized numpy.

    Keterbatasan
    ------------
    Clipping pada ekor distribusi (proporsi sangat kecil, ~0.3% untuk
    sigma_coverage=3.0) menyebabkan sedikit penumpukan probabilitas
    tepat di rho_min/rho_max dibanding log-normal murni tanpa batas.
    Ini adalah trade-off yang disengaja agar seluruh sampel tetap
    dalam rentang fisis Telford yang valid.
    """
    log_min = np.log10(resistivity_range.rho_min)
    log_max = np.log10(resistivity_range.rho_max)
    mu = (log_min + log_max) / 2.0
    sigma = (log_max - log_min) / (2.0 * sigma_coverage)

    log_samples = rng.normal(loc=mu, scale=sigma, size=n_samples)
    log_samples_clipped = np.clip(log_samples, log_min, log_max)
    resistivities = np.power(10.0, log_samples_clipped)

    # Pengaman numerik: transformasi log10 -> power(10, x) dapat
    # menghasilkan floating-point overshoot pada orde ~1e-12 relatif
    # (misal 10**log10(2000) -> 2000.0000000000002) akibat round-trip
    # representasi biner. Clip eksplisit pada ruang linear menjamin
    # HARD GUARANTEE bahwa seluruh sampel berada dalam rentang Telford
    # [rho_min, rho_max], yang penting untuk validitas ilmiah dataset.
    return np.clip(
        resistivities, resistivity_range.rho_min, resistivity_range.rho_max
    )


def sample_thickness(
    rng: Generator,
    config: GeologicalModelConfig,
    n_samples: int = 1,
) -> np.ndarray:
    """Membangkitkan ketebalan lapisan dari distribusi uniform.

    Teori
    -----
    Berbeda dengan resistivitas, ketebalan lapisan TIDAK memiliki dasar
    fisis kuat untuk mengikuti log-normal secara spesifik dalam konteks
    penelitian ini (tidak ada hukum multiplikatif yang mendasari
    ketebalan sedimen/lapukan pada skala generik). Oleh karena itu
    digunakan distribusi uniform pada rentang realistis yang ditentukan
    `GeologicalModelConfig` sebagai pendekatan konservatif dan mudah
    diinterpretasikan (maximum entropy principle untuk rentang terbatas
    tanpa informasi prior tambahan).

    Parameters
    ----------
    rng : np.random.Generator
        Generator angka acak.
    config : GeologicalModelConfig
        Konfigurasi rentang ketebalan (thickness_min_m, thickness_max_m).
    n_samples : int, default 1
        Jumlah sampel ketebalan.

    Returns
    -------
    np.ndarray, shape (n_samples,)
        Ketebalan lapisan (meter).
    """
    return rng.uniform(
        low=config.thickness_min_m,
        high=config.thickness_max_m,
        size=n_samples,
    )


def generate_single_model(
    rng: Generator,
    target_lithology: str,
    geo_config: GeologicalModelConfig = GEOLOGICAL_MODEL_CONFIG,
) -> GeologicalModel:
    """Membangkitkan satu model geologi sintetik multi-lapisan (2-4 lapisan).

    Struktur model (constrained randomization)
    --------------------------------------------
    - Jumlah lapisan N ditarik acak dari {min_layers, ..., max_layers}.
    - Lapisan 1 (indeks 0): selalu OVERBURDEN (representasi tanah
      penutup/lapukan umum), TIDAK menjadi label klasifikasi.
    - Lapisan ke-2 (indeks target_layer_index, default = 1): litologi
      TARGET yang ditentukan oleh argumen `target_lithology`. INI YANG
      MENJADI LABEL supervised learning.
    - Lapisan tambahan (jika N > 2): ditarik dari populasi acak seluruh
      TARGET_LITHOLOGIES lain (merepresentasikan lapisan bawah yang
      tidak diketahui / bukan fokus investigasi), dan lapisan terakhir
      (jika N == 4) dapat berupa BASEMENT.

    Parameters
    ----------
    rng : np.random.Generator
        Generator angka acak (untuk reproducibility, harus diturunkan
        dari seed global yang sama, lihat notebook 01).
    target_lithology : str
        Nama litologi target, harus salah satu key dari
        `config.TARGET_LITHOLOGIES`.
    geo_config : GeologicalModelConfig, default GEOLOGICAL_MODEL_CONFIG
        Parameter struktur model (rentang jumlah lapisan, ketebalan).

    Returns
    -------
    GeologicalModel
        Objek model geologi sintetik siap digunakan untuk forward
        modelling (Notebook 2).

    Raises
    ------
    ValueError
        Jika `target_lithology` bukan salah satu litologi yang
        terdaftar di `config.TARGET_LITHOLOGIES`.

    Kompleksitas
    ------------
    O(N) dengan N = jumlah lapisan (maksimum 4) - operasi trivial,
    dominan overhead adalah pemanggilan RNG.

    Asumsi
    ------
    1. Model 1D horizontal-layered (tidak ada dip/lateral heterogeneity).
    2. Lapisan target selalu berada pada indeks tetap (target_layer_index),
       BUKAN pada posisi acak - ini penyederhanaan yang disengaja agar
       label klasifikasi konsisten secara struktural (jika posisi target
       juga acak, masalah menjadi "deteksi + klasifikasi" yang di luar
       cakupan penelitian pertama ini; lihat saran novelty di Notebook 7
       untuk potensi pengembangan).
    """
    if target_lithology not in TARGET_LITHOLOGIES:
        raise ValueError(
            f"target_lithology '{target_lithology}' tidak dikenal. "
            f"Pilihan valid: {list(TARGET_LITHOLOGIES.keys())}"
        )

    n_layers = int(rng.integers(geo_config.min_layers, geo_config.max_layers + 1))

    resistivities: list[float] = []
    layer_labels: list[str] = []

    other_lithology_names = [
        name for name in TARGET_LITHOLOGIES if name != target_lithology
    ]

    for layer_idx in range(n_layers):
        if layer_idx == 0:
            # Lapisan permukaan: overburden
            rho = sample_lognormal_resistivity(rng, OVERBURDEN_RANGE, n_samples=1)[0]
            resistivities.append(rho)
            layer_labels.append(OVERBURDEN_RANGE.name)

        elif layer_idx == geo_config.target_layer_index:
            # Lapisan target: litologi yang menjadi label
            rho = sample_lognormal_resistivity(
                rng, TARGET_LITHOLOGIES[target_lithology], n_samples=1
            )[0]
            resistivities.append(rho)
            layer_labels.append(target_lithology)

        elif layer_idx == n_layers - 1 and n_layers == geo_config.max_layers:
            # Lapisan paling dalam pada model 4-layer: basement
            rho = sample_lognormal_resistivity(rng, BASEMENT_RANGE, n_samples=1)[0]
            resistivities.append(rho)
            layer_labels.append(BASEMENT_RANGE.name)

        else:
            # Lapisan tambahan (jika ada): litologi lain secara acak,
            # merepresentasikan heterogenitas bawah permukaan yang
            # bukan fokus label, namun tetap mempengaruhi kurva ρa.
            other_name = rng.choice(other_lithology_names)
            rho = sample_lognormal_resistivity(
                rng, TARGET_LITHOLOGIES[other_name], n_samples=1
            )[0]
            resistivities.append(rho)
            layer_labels.append(f"{other_name} (non-target layer)")

    thicknesses = sample_thickness(rng, geo_config, n_samples=n_layers - 1)

    return GeologicalModel(
        resistivities=np.array(resistivities, dtype=np.float64),
        thicknesses=np.array(thicknesses, dtype=np.float64),
        layer_labels=layer_labels,
        target_lithology=target_lithology,
        n_layers=n_layers,
    )


def compute_resistivity_contrast(model: GeologicalModel) -> np.ndarray:
    """Menghitung rasio kontras resistivitas antar lapisan berurutan.

    Teori
    -----
    Kontras resistivitas rho_(i+1)/rho_i adalah indikator kuantitatif
    seberapa besar potensi fenomena ekuivalensi/suppression terjadi
    pada model tersebut (Ghosh, 1971). Kontras mendekati 1 (lapisan
    hampir tidak berbeda resistivitasnya) atau kontras sangat ekstrem
    (>100x) dikombinasikan dengan lapisan tipis dapat menyebabkan
    lapisan tersebut "tidak terlihat" pada kurva apparent resistivity.

    Parameters
    ----------
    model : GeologicalModel
        Model geologi yang akan dihitung kontrasnya.

    Returns
    -------
    np.ndarray, shape (n_layers - 1,)
        Rasio rho_(i+1) / rho_i untuk setiap pasangan lapisan berurutan.

    Kegunaan
    --------
    Nilai ini dikumpulkan secara agregat pada Notebook 3 (Dataset
    Generator) untuk melaporkan statistik deskriptif proporsi sampel
    yang berpotensi berada pada "equivalence zone" - bagian penting
    dari transparansi metodologis paper (Section: Limitations).
    """
    return model.resistivities[1:] / model.resistivities[:-1]
