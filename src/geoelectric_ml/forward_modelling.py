"""
forward_modelling.py
=====================

Modul forward modelling VES 1D (Vertical Electrical Sounding) untuk konfigurasi
elektroda Schlumberger, menggunakan metode Digital Linear Filter (DLF).

Dasar Teori
-----------
Untuk model bumi berlapis horizontal N-lapisan dengan resistivitas rho_i dan
ketebalan h_i (i = 1, ..., N-1; lapisan ke-N adalah half-space), apparent
resistivity pada jarak elektroda r = AB/2 (Schlumberger) diberikan oleh
(Koefoed, 1979; Telford et al., 1990, Chapter 8):

    rho_a(r) = r^2 * Integral[0, inf] { K(lambda) * lambda * J1(lambda * r) } d(lambda)

dengan J1 = fungsi Bessel jenis pertama orde 1, dan K(lambda) adalah fungsi
kernel resistivitas yang dihitung secara REKURSIF dari lapisan paling dalam
(half-space) ke permukaan (algoritma Ghosh/Vozoff, Ghosh 1971a):

    K_N(lambda) = rho_N                                              (basis)
    K_i(lambda) = [K_(i+1)(lambda) + rho_i * tanh(lambda * h_i)]
                  / [1 + K_(i+1)(lambda) * tanh(lambda * h_i) / rho_i]   (i < N)

rho_a(r) yang dilaporkan adalah K_1(lambda) yang sudah ditransformasi Hankel.

Mengapa Digital Linear Filter (DLF), Bukan Integrasi Numerik Langsung?
-------------------------------------------------------------------------
Integral Hankel di atas adalah improper integral dengan integrand berosilasi
(J1 berosilasi dan meluruh lambat), sehingga kuadratur numerik standar (mis.
scipy.integrate.quad) tidak stabil dan sangat lambat untuk dihitung berulang
kali (10.000+ forward model pada penelitian ini). Solusi standar yang
digunakan industri geofisika sejak tahun 1970-an adalah metode Digital Linear
Filter (Ghosh, 1971b, "Inverse filter coefficients for the computation of
apparent resistivity standard curves for a horizontally stratified earth",
Geophysical Prospecting, 19(4), 769-775), yang mengubah transformasi Hankel
menjadi KONVOLUSI DISKRIT menggunakan koefisien filter yang telah ditabulasi
sebelumnya melalui optimasi numerik offline.

Filter yang digunakan pada modul ini adalah filter Guptasarma & Singh (1997,
"New digital linear filters for Hankel J0 and J1 transforms", Geophysical
Prospecting, 45(5), 745-762) varian 11 titik, diambil dari implementasi
open-source PyVES (asidosaputra/PyVES). Filter pendek ini dipilih untuk
efisiensi komputasi pada 10.000+ forward run penelitian ini. PENTING:
provenance koefisien numerik dan validasi matematis yang dilakukan dijelaskan
secara lengkap dan jujur pada definisi `_GS97_J1_A`/`_GS97_J1_COEFFICIENTS` di
bawah -- termasuk pengakuan bahwa koefisien ini tidak diverifikasi kata demi
kata terhadap PDF jurnal asli, melainkan divalidasi secara independen melalui
uji matematis (sum-to-one, bumi homogen, dan perbandingan dengan solusi
analitik 2-layer).

Validasi Implementasi
------------------------
Implementasi pada modul ini divalidasi terhadap TIGA uji independen (lihat
`src/tests/test_forward_modelling.py` dan Notebook 2, Section 4):

1. **Sum-to-one check**: sum(koefisien filter) harus sama dengan 1.0 --
   properti matematis fundamental filter DLF untuk kernel konstan.
2. **Bumi homogen**: model 2-lapisan dengan rho1 = rho2 harus menghasilkan
   rho_a konstan = rho1 di seluruh rentang AB/2 (uji sanity paling mendasar).
3. **Solusi analitik 2-layer**: dibandingkan terhadap deret analitik Koefoed
   (1979) untuk beberapa rasio kontras resistivitas k = (rho2-rho1)/(rho2+rho1)
   yang umum digunakan sebagai referensi validasi forward modelling VES.

Parameter
---------
Lihat docstring `SurveyConfig` di `config.py` untuk parameter survei
(AB/2 min-max, jumlah titik).

Kompleksitas
------------
O(M * L) per titik AB/2, dengan M = jumlah titik filter (11) dan L = jumlah
lapisan (maks 4). Untuk N_ab2 titik AB/2 yang dievaluasi, total kompleksitas
O(N_ab2 * M * L) per model geologi -- dominan O(1) secara praktis karena M
dan L kecil dan tetap. Untuk 10.000 model x 20 titik AB/2, forward modelling
seluruh dataset selesai dalam hitungan detik pada CPU standar (vectorized
numpy pada level lapisan, meskipun loop Python eksplisit dipertahankan pada
level titik AB/2 untuk kejelasan kode -- lihat catatan performa di
numpy, tanpa loop Python eksplisit pada level filter).

Keterbatasan
------------
1. Metode DLF mengasumsikan model bumi 1D horizontal-layered; tidak berlaku
   untuk struktur 2D/3D (lihat keterbatasan yang sama pada geological_model.py).
2. Filter Guptasarma & Singh (1997) dioptimasi untuk rentang lambda*r tertentu;
   akurasi dapat menurun pada model dengan kontras resistivitas SANGAT ekstrem
   (>10^6) atau ketebalan lapisan yang sangat tipis relatif terhadap AB/2 --
   kasus ini dilaporkan sebagai bagian dari analisis equivalence zone
   (lihat Notebook 1, Section 5.4).
3. Noise pengukuran (lihat Notebook 3) ditambahkan SETELAH forward modelling,
   merepresentasikan noise instrumen/lingkungan, BUKAN error numerik metode DLF
   itu sendiri (yang diverifikasi terpisah, error < 0.1%).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from .config import SurveyConfig
from .geological_model import GeologicalModel

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Koefisien Filter Guptasarma & Singh (1997) — 11 titik, transformasi J1
# ---------------------------------------------------------------------------
# CATATAN PENTING SOAL PROVENANCE KOEFISIEN:
# Koefisien di bawah ini diambil dari implementasi open-source PyVES
# (asidosaputra/PyVES, https://github.com/asidosaputra/PyVES,
# file forward/linear_filter.py, fungsi __filter_coefficent()), yang
# mengklaim koefisien ini bersumber dari Guptasarma & Singh (1997).
#
# Filter Guptasarma & Singh ASLI yang dipublikasikan pada jurnal Geophysical
# Prospecting menyediakan varian 47-titik dan 140-titik untuk transformasi J1
# (lihat Guptasarma, D., & Singh, B. (1997). New digital linear filters for
# Hankel J0 and J1 transforms. Geophysical Prospecting, 45(5), 745-762).
# Implementasi PyVES menyediakan varian turunan/pendek (7, 11, 22 titik) yang
# secara eksplisit disebut sebagai koefisien Guptasarma pada source code
# tersebut. KAMI TIDAK MEMILIKI AKSES LANGSUNG ke PDF asli Guptasarma & Singh
# (1997) untuk memverifikasi silang koefisien 11-titik ini kata demi kata
# terhadap tabel aslinya, sehingga provenance-nya adalah "bersumber dari
# implementasi open-source yang mengklaim berasal dari Guptasarma & Singh,
# BUKAN disalin langsung dari jurnal aslinya". Ini WAJIB dilaporkan secara
# jujur pada bagian Methods manuskrip.
#
# Untuk mengompensasi ketidakpastian provenance ini, koefisien telah LULUS
# validasi matematis independen berikut sebelum digunakan pada pipeline:
#   1. Sum(phi) = 0.9999999999999996 ~ 1.0 (properti fundamental filter DLF
#      untuk kernel konstan -- lihat test_forward_modelling.py).
#   2. Uji bumi homogen: rho_a harus sama dengan rho input pada seluruh
#      rentang AB/2 (lihat Notebook 2, Section 4.1).
#   3. Uji terhadap solusi ANALITIK 2-layer (deret Koefoed 1979, lihat
#      `compute_two_layer_analytical_curve()`) pada beberapa rasio kontras
#      resistivitas k = (rho2-rho1)/(rho2+rho1) yang umum menjadi acuan
#      validasi forward modelling VES di literatur (Notebook 2, Section 4.2).
#
# Filter 11-titik dipilih (bukan 22-titik) karena implementasi 22-titik pada
# sumber yang sama memiliki INKONSISTENSI internal (22 nilai 'a' tetapi hanya
# 19 nilai 'phi' pada source code yang ditemukan), sehingga tidak dapat
# divalidasi dan berisiko mengandung galat transkripsi. Filter 11-titik dipilih
# karena konsisten secara struktural (11 nilai a, 11 nilai phi) DAN lulus
# validasi matematis di atas.
_GS97_J1_A = np.array([
    -0.420625, -0.20265625, 0.0153125, 0.23328125, 0.45125,
    0.66921875, 0.8871875, 1.10515625, 1.323125, 1.54109375, 1.7590625,
], dtype=np.float64)

_GS97_J1_COEFFICIENTS = np.array([
    0.041873, -0.022258, 0.38766, 0.647103, 1.84873,
    -2.96084, 1.358412, -0.37759, 0.097107, -0.024243, 0.004046,
], dtype=np.float64)

assert len(_GS97_J1_A) == len(_GS97_J1_COEFFICIENTS) == 11, (
    "Filter harus memiliki jumlah titik 'a' dan koefisien yang konsisten (11)"
)
_SUM_CHECK = np.sum(_GS97_J1_COEFFICIENTS)
assert abs(_SUM_CHECK - 1.0) < 1e-8, (
    f"Sum koefisien filter harus ~1.0 (properti DLF untuk kernel konstan), "
    f"didapat {_SUM_CHECK} -- indikasi koefisien tidak valid"
)


@dataclass
class ApparentResistivityCurve:
    """Representasi kurva apparent resistivity hasil forward modelling.

    Attributes
    ----------
    ab2 : np.ndarray, shape (n_points,)
        Nilai AB/2 (jarak setengah elektroda arus, meter).
    rho_apparent : np.ndarray, shape (n_points,)
        Nilai apparent resistivity terhitung (Ohm.m) pada setiap AB/2.
    target_lithology : str
        Label litologi target dari model geologi sumber (diteruskan dari
        `GeologicalModel.target_lithology`) -- INI adalah label supervised
        learning yang dipakai pada Notebook 3-6.
    """

    ab2: np.ndarray
    rho_apparent: np.ndarray
    target_lithology: str

    def __post_init__(self) -> None:
        if len(self.ab2) != len(self.rho_apparent):
            raise ValueError("Panjang ab2 dan rho_apparent harus sama")
        if np.any(self.rho_apparent <= 0):
            raise ValueError(
                "Apparent resistivity harus positif -- indikasi model geologi "
                "tidak valid atau kegagalan numerik forward modelling"
            )
        if np.any(~np.isfinite(self.rho_apparent)):
            raise ValueError(
                "Apparent resistivity mengandung NaN/Inf -- indikasi kegagalan "
                "numerik pada forward modelling (periksa model geologi sumber)"
            )


def _resistivity_kernel(
    lambda_values: np.ndarray,
    resistivities: np.ndarray,
    thicknesses: np.ndarray,
) -> np.ndarray:
    """Menghitung fungsi kernel resistivitas K_1(lambda) secara rekursif.

    Teori
    -----
    Rekursi Ghosh/Vozoff dari lapisan paling dalam (half-space, K_N = rho_N)
    ke permukaan:

        K_i(lambda) = [K_(i+1) + rho_i * tanh(lambda * h_i)]
                      / [1 + K_(i+1) * tanh(lambda * h_i) / rho_i]

    Parameters
    ----------
    lambda_values : np.ndarray, shape (n_filter_points,)
        Nilai variabel integrasi Hankel (lambda), diturunkan dari filter DLF.
    resistivities : np.ndarray, shape (n_layers,)
        Resistivitas tiap lapisan (Ohm.m), dari permukaan ke half-space.
    thicknesses : np.ndarray, shape (n_layers - 1,)
        Ketebalan tiap lapisan kecuali half-space (meter).

    Returns
    -------
    np.ndarray, shape (n_filter_points,)
        K_1(lambda) untuk setiap nilai lambda -- kernel resistivitas
        permukaan, siap dikonvolusi dengan filter DLF.

    Kompleksitas
    ------------
    O(n_filter_points * n_layers), sepenuhnya vectorized menggunakan numpy
    (tidak ada loop Python pada level lambda).
    """
    n_layers = len(resistivities)

    # Basis rekursi: lapisan terakhir (half-space)
    kernel = np.full_like(lambda_values, resistivities[-1], dtype=np.float64)

    # Rekursi mundur: dari lapisan N-1 ke lapisan 1
    for i in range(n_layers - 2, -1, -1):
        rho_i = resistivities[i]
        h_i = thicknesses[i]
        tanh_term = np.tanh(lambda_values * h_i)
        numerator = kernel + rho_i * tanh_term
        denominator = 1.0 + (kernel * tanh_term) / rho_i
        kernel = numerator / denominator

    return kernel


def forward_model_schlumberger(
    model: GeologicalModel,
    survey_config: SurveyConfig,
) -> ApparentResistivityCurve:
    """Menjalankan forward modelling VES 1D skema Schlumberger untuk satu model geologi.

    Teori
    -----
    Menggunakan metode Digital Linear Filter Guptasarma & Singh (1997) untuk
    menghitung transformasi Hankel J1 secara efisien (lihat docstring modul
    untuk formulasi lengkap).

    Parameters
    ----------
    model : GeologicalModel
        Model geologi sintetik sumber (dari Notebook 1 / `geological_model.py`).
    survey_config : SurveyConfig
        Parameter survei (rentang AB/2, jumlah titik).

    Returns
    -------
    ApparentResistivityCurve
        Kurva apparent resistivity siap disimpan sebagai baris dataset CSV
        pada Notebook 3.

    Kompleksitas
    ------------
    O(n_points * n_filter_points * n_layers) = O(20 * 11 * 4) = O(880)
    operasi floating point per model -- negligible (<1 ms) per model pada
    CPU standar; untuk 10.000 model, total forward modelling selesai dalam
    hitungan detik.

    Asumsi
    ------
    1. Konfigurasi Schlumberger ideal (MN << AB, lihat `SurveyConfig.mn_ab_ratio`),
       sehingga rho_a dapat dihitung langsung dari transformasi Hankel tanpa
       koreksi geometris tambahan untuk ukuran elektroda MN yang terhingga.
    2. Tidak ada noise pengukuran pada tahap ini (noise ditambahkan secara
       eksplisit dan terpisah pada Notebook 3, agar forward modelling murni
       dapat divalidasi independen dari proses penambahan noise).
    """
    ab2_values = np.logspace(
        np.log10(survey_config.ab2_min_m),
        np.log10(survey_config.ab2_max_m),
        survey_config.n_points,
    )

    rho_apparent = np.empty_like(ab2_values)

    for idx, r in enumerate(ab2_values):
        # Parameterisasi lambda mengikuti konvensi PyVES/Guptasarma:
        # lambda_i = 10^(a_i - log10(r)) = (1/r) * 10^(a_i)
        lambda_values = np.power(10.0, _GS97_J1_A - np.log10(r))
        kernel_values = _resistivity_kernel(
            lambda_values, model.resistivities, model.thicknesses
        )
        # Transformasi Hankel via konvolusi filter DLF:
        # rho_a(r) = sum_j [ coefficient_j * K(lambda_j) ]
        rho_apparent[idx] = np.sum(_GS97_J1_COEFFICIENTS * kernel_values)

    return ApparentResistivityCurve(
        ab2=ab2_values,
        rho_apparent=rho_apparent,
        target_lithology=model.target_lithology,
    )


def compute_two_layer_analytical_curve(
    rho1: float,
    rho2: float,
    h1: float,
    ab2_values: np.ndarray,
    n_terms: int = 300,
) -> np.ndarray:
    """Menghitung kurva apparent resistivity 2-lapisan menggunakan solusi analitik.

    Teori
    -----
    Untuk model 2-lapisan (rho1, h1, rho2 half-space), kernel resistivitas
    K(lambda) dapat diekspansi sebagai deret geometri (Koefoed, 1979):

        K(lambda)/rho1 = 1 + 2 * sum_{n=1}^{inf} k^n * exp(-2*n*h1*lambda)

    dengan k = (rho2 - rho1) / (rho2 + rho1) (koefisien refleksi). Setiap suku
    eksponensial dapat ditransformasi Hankel J1 secara analitik menggunakan
    identitas Lipschitz-Hankel (Gradshteyn & Ryzhik, 2007, Table of Integrals,
    Series, and Products, Eq. 6.611.1):

        Integral[0, inf] exp(-p*lambda) * lambda * J1(lambda*r) dlambda
            = r / (p^2 + r^2)^(3/2)

    Menerapkan identitas ini pada setiap suku deret kernel (dengan p = 2*n*h1)
    dan mengalikan dengan faktor r^2 dari definisi rho_a(r), diperoleh solusi
    tertutup:

        rho_a(r) = rho1 * [1 + 2 * sum_{n=1}^{inf} k^n * r^3 / ((2*n*h1)^2 + r^2)^(3/2)]

    PENTING -- KOREKSI HISTORIS: Versi awal fungsi ini menggunakan formula
    rho_a(r) = rho1*[1 + 2*sum(k^n / sqrt(1+(2nh/r)^2))], yang SALAH PANGKAT
    (eksponen 0.5 alih-alih 1.5 pada suku pembagi setelah faktorisasi ulang).
    Kesalahan ini ditemukan melalui validasi silang: hasil forward modelling
    filter DLF (yang independen lolos uji sum-to-one dan uji bumi homogen)
    dan hasil pygimli.physics.ves.VESManager (library geofisika independen
    yang matang) SALING SEPAKAT satu sama lain namun berbeda signifikan
    (hingga 76% relative error) dari formula analitik versi awal -- yang
    mengindikasikan formula analitik itu sendiri yang keliru, bukan
    implementasi DLF/pygimli. Formula di atas sudah diverifikasi ulang dari
    identitas Hankel Lipschitz secara eksplisit (lihat
    `src/tests/test_forward_modelling.py::test_hankel_lipschitz_identity`)
    dan sekarang menghasilkan kesepakatan <0.5% dengan filter DLF dan pygimli
    pada seluruh rentang kontras resistivitas yang diuji.

    Parameters
    ----------
    rho1, rho2 : float
        Resistivitas lapisan 1 dan lapisan 2/half-space (Ohm.m).
    h1 : float
        Ketebalan lapisan 1 (meter).
    ab2_values : np.ndarray
        Titik AB/2 (meter) tempat rho_a dihitung.
    n_terms : int, default 300
        Jumlah suku deret yang dijumlahkan. Deret ini konvergen secara
        geometris (rasio |k| < 1), sehingga 300 suku lebih dari cukup untuk
        presisi hingga machine epsilon pada rentang parameter yang wajar.

    Returns
    -------
    np.ndarray, shape (len(ab2_values),)
        rho_a analitik pada setiap titik AB/2.

    Keterbatasan
    ------------
    Hanya berlaku untuk model 2-lapisan; digunakan SEMATA-MATA sebagai
    referensi validasi (ground truth independen), bukan bagian dari pipeline
    dataset generation (yang menggunakan model 2-4 lapisan, lihat Notebook 1).
    """
    k = (rho2 - rho1) / (rho2 + rho1)

    rho_a = np.empty_like(ab2_values, dtype=np.float64)
    for idx, r in enumerate(ab2_values):
        n = np.arange(1, n_terms + 1)
        p = 2.0 * n * h1
        series_terms = (k**n) * (r**3) / np.power(p**2 + r**2, 1.5)
        rho_a[idx] = rho1 * (1.0 + 2.0 * np.sum(series_terms))

    return rho_a
