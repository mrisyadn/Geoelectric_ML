"""
config.py
=========

Modul konfigurasi terpusat untuk penelitian klasifikasi litologi berbasis
data geolistrik sintetik.

Tujuan Ilmiah
-------------
Seluruh parameter penelitian (rentang resistivitas, skema elektroda,
jumlah kelas, ukuran dataset, random seed) didefinisikan di SATU tempat.
Ini adalah praktik reproducibility standar (Wilkinson et al., 2016 -
FAIR Data Principles; Sandve et al., 2013, PLOS Computational Biology,
"Ten Simple Rules for Reproducible Computational Research") sehingga:

1. Tidak ada "magic number" tersebar di berbagai notebook.
2. Perubahan parameter (misal menambah litologi baru) cukup dilakukan
   di satu file, tidak perlu menelusuri seluruh pipeline.
3. File ini dapat di-hash / di-version-control secara terpisah untuk
   audit trail penelitian.

Dasar Ilmiah Rentang Resistivitas
----------------------------------
Rentang resistivitas litologi diadaptasi dari:

- Telford, W. M., Geldart, L. P., & Sheriff, R. E. (1990).
  *Applied Geophysics* (2nd ed.), Table 5.1, Cambridge University Press.
- Loke, M. H. (2004). *Tutorial: 2-D and 3-D Electrical Imaging Surveys*.
  Geotomo Software.
- Reynolds, J. M. (2011). *An Introduction to Applied and Environmental
  Geophysics* (2nd ed.), Wiley-Blackwell.

CATATAN ILMIAH PENTING:
Rentang asli Telford untuk beberapa litologi (misalnya sandstone,
1 - 6.4x10^8 Ohm.m) mencakup nilai ekstrem yang merepresentasikan
kondisi mineralogi murni/kering total dan TIDAK representatif untuk
konteks survei ERT/VES dangkal (eksplorasi air tanah, geoteknik,
kedalaman puluhan-ratusan meter). Rentang pada modul ini telah
dipersempit ke rentang yang secara hidrogeologi masuk akal untuk
survei dangkal, mengikuti rekomendasi Loke (2004) dan Reynolds (2011).
Penyempitan ini WAJIB dilaporkan secara eksplisit di bagian Methods
paper sebagai bentuk transparansi ilmiah (bukan menyembunyikan bahwa
rentang Telford asli lebih luas).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final


# ---------------------------------------------------------------------------
# 1. RANDOM SEED (Reproducibility)
# ---------------------------------------------------------------------------
GLOBAL_RANDOM_SEED: Final[int] = 42
"""Seed tunggal yang digunakan di seluruh pipeline (numpy, scikit-learn,
XGBoost, LightGBM, CatBoost) untuk menjamin hasil dapat direproduksi
secara identik pada mesin yang berbeda (Colab session berbeda)."""


# ---------------------------------------------------------------------------
# 2. RENTANG RESISTIVITAS LITOLOGI (Ohm.m)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LithologyResistivityRange:
    """Rentang resistivitas untuk satu jenis litologi.

    Attributes
    ----------
    name : str
        Nama litologi.
    rho_min : float
        Batas bawah resistivitas (Ohm.m).
    rho_max : float
        Batas atas resistivitas (Ohm.m).
    reference : str
        Sitasi sumber rentang nilai (wajib diisi, tidak boleh kosong,
        untuk menjaga scientific traceability).
    """

    name: str
    rho_min: float
    rho_max: float
    reference: str

    def __post_init__(self) -> None:
        if self.rho_min <= 0 or self.rho_max <= 0:
            raise ValueError(
                f"Resistivitas harus positif (hukum fisika): {self.name}"
            )
        if self.rho_min >= self.rho_max:
            raise ValueError(
                f"rho_min harus < rho_max untuk litologi {self.name}"
            )


# Rentang resistivitas TARGET LITHOLOGY (5 kelas utama penelitian).
# Digunakan sebagai populasi lapisan ke-2 (target) dalam model geologi.
TARGET_LITHOLOGIES: Final[dict[str, LithologyResistivityRange]] = {
    "Clay": LithologyResistivityRange(
        name="Clay",
        rho_min=1.0,
        rho_max=100.0,
        reference="Telford et al. (1990), Table 5.1",
    ),
    "Sand": LithologyResistivityRange(
        name="Sand",
        rho_min=20.0,
        rho_max=2000.0,
        reference="Telford et al. (1990); Loke (2004)",
    ),
    "Sandstone": LithologyResistivityRange(
        name="Sandstone",
        rho_min=50.0,
        rho_max=4000.0,
        reference=(
            "Telford et al. (1990), disempitkan mengikuti Loke (2004) "
            "untuk konteks saturated-to-moderately-weathered sandstone "
            "pada kedalaman survei dangkal (lihat catatan modul)"
        ),
    ),
    "Andesite": LithologyResistivityRange(
        name="Andesite",
        rho_min=100.0,
        rho_max=10_000.0,
        reference="Telford et al. (1990); Reynolds (2011), weathered-fresh volcanic rock",
    ),
    "Granite": LithologyResistivityRange(
        name="Granite",
        rho_min=1_000.0,
        rho_max=100_000.0,
        reference="Telford et al. (1990), Table 5.1, weathered-fresh granite",
    ),
}

# Rentang resistivitas OVERBURDEN (lapisan permukaan / lapisan 1).
# Direpresentasikan sebagai campuran topsoil/lapukan, TIDAK menjadi label,
# hanya konteks geologi realistis di atas litologi target.
OVERBURDEN_RANGE: Final[LithologyResistivityRange] = LithologyResistivityRange(
    name="Overburden (topsoil/regolith)",
    rho_min=10.0,
    rho_max=500.0,
    reference="Telford et al. (1990); Reynolds (2011), typical topsoil range",
)

# Rentang resistivitas BASEMENT (lapisan dasar, hanya muncul jika N_layer >= 3).
BASEMENT_RANGE: Final[LithologyResistivityRange] = LithologyResistivityRange(
    name="Basement (undifferentiated bedrock)",
    rho_min=500.0,
    rho_max=50_000.0,
    reference="Telford et al. (1990), generalized crystalline/consolidated basement",
)


# ---------------------------------------------------------------------------
# 3. PARAMETER MODEL GEOLOGI (Struktur Lapisan)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class GeologicalModelConfig:
    """Parameter untuk pembangkitan model geologi sintetik multi-lapisan.

    Desain: jumlah lapisan bervariasi (2-4) untuk merepresentasikan
    heterogenitas geologi riil, dengan constrained randomization untuk
    menghindari model yang secara fisis tidak masuk akal (lihat
    docstring modul `geological_model.py`).
    """

    min_layers: int = 2
    max_layers: int = 4

    # Lapisan target (yang menjadi label klasifikasi) selalu berada
    # pada indeks lapisan ke-2 (index 1) dari permukaan, karena secara
    # hidrogeologi ini adalah zona yang paling umum menjadi objek
    # investigasi (di bawah tanah penutup, di atas lapisan lebih dalam).
    target_layer_index: int = 1

    # Ketebalan lapisan (meter). Dibatasi rentang realistis agar tidak
    # menghasilkan lapisan "invisible" yang ekstrem tipis atau tidak
    # wajar tebal untuk survei VES dangkal (AB/2 maks 150 m).
    thickness_min_m: float = 2.0
    thickness_max_m: float = 40.0

    # Kedalaman lapisan terakhir dianggap semi-infinite (half-space)
    # sesuai asumsi standar forward modelling VES 1D.


# ---------------------------------------------------------------------------
# 4. PARAMETER SURVEI GEOLISTRIK (Skema Schlumberger)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SurveyConfig:
    """Parameter akuisisi VES sintetik (skema Schlumberger).

    AB/2 dipilih logarithmically spaced mengikuti praktik standar
    survei VES lapangan (Koefoed, 1979, *Geosounding Principles 1:
    Resistivity Sounding Measurements*, Elsevier) di mana spacing
    logaritmik memberikan resolusi lebih baik pada kedalaman dangkal
    sekaligus mencakup rentang kedalaman investigasi yang luas.
    """

    ab2_min_m: float = 1.5
    ab2_max_m: float = 150.0
    n_points: int = 20

    # Rasio MN/AB (aturan Schlumberger: MN/AB <= 1/5, idealnya <= 1/10-1/20
    # agar asumsi dipole/gradien tetap valid).
    mn_ab_ratio: float = 0.05  # MN/AB = 1/20


# ---------------------------------------------------------------------------
# 5. PARAMETER DATASET
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DatasetConfig:
    """Parameter ukuran dan keseimbangan dataset."""

    n_samples_per_class: int = 2000
    noise_levels_percent: tuple[float, ...] = (0.0, 5.0, 10.0, 20.0)

    @property
    def class_names(self) -> tuple[str, ...]:
        return tuple(TARGET_LITHOLOGIES.keys())

    @property
    def n_classes(self) -> int:
        return len(self.class_names)

    @property
    def total_samples(self) -> int:
        return self.n_samples_per_class * self.n_classes


# ---------------------------------------------------------------------------
# Instance default siap pakai (import langsung di notebook)
# ---------------------------------------------------------------------------
GEOLOGICAL_MODEL_CONFIG: Final[GeologicalModelConfig] = GeologicalModelConfig()
SURVEY_CONFIG: Final[SurveyConfig] = SurveyConfig()
DATASET_CONFIG: Final[DatasetConfig] = DatasetConfig()
