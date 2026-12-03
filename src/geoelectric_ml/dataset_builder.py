"""
dataset_builder.py
====================

Modul pembangun dataset CSV final dari kurva apparent resistivity, termasuk
penambahan noise multiplikatif Gaussian untuk simulasi kondisi pengukuran
lapangan riil.

Dasar Teori: Model Noise Multiplikatif pada Data VES
--------------------------------------------------------
Noise pada pengukuran resistivitas lapangan TIDAK bersifat aditif konstan,
melainkan multiplikatif dan proporsional terhadap magnitudo sinyal. Ini
merupakan konsekuensi langsung dari sumber-sumber noise dominan pada
akuisisi VES/ERT (Loke, 2004, "Tutorial: 2-D and 3-D Electrical Imaging
Surveys"; Aizebeokhai, Olayinka, & Singh, 2010, "Application of 3D geoelectrical
resistivity imaging for foundation studies", International Journal of Physical
Sciences, 5(6), 621-632):

1. Noise kontak elektroda-tanah (contact resistance noise) yang skalanya
   berkorelasi dengan resistivitas medium terukur.
2. Self-potential dan noise telluric yang termodulasi oleh magnitudo sinyal.
3. Ketidakpastian instrumen yang secara umum dispesifikasikan produsen sebagai
   PERSENTASE dari pembacaan (bukan nilai absolut tetap), misalnya "+/- 0.5%
   of reading" pada spesifikasi resistivitymeter komersial.

Formulasi yang digunakan modul ini (mengikuti konvensi standar Loke, 2004,
dan banyak studi robustness ML pada data geofisika):

    rho_a_noisy(r) = rho_a(r) * (1 + N(0, sigma^2))

dengan sigma = noise_level_percent / 100, dan noise diterapkan SECARA
INDEPENDEN pada setiap titik AB/2 (bukan noise tunggal yang diskalakan ke
seluruh kurva), merepresentasikan noise pengukuran yang bervariasi antar
titik akibat faktor lokal seperti variasi kontak elektroda per titik ukur.

Mengapa BUKAN Noise Aditif Konstan atau Noise pada Ruang Log?
-------------------------------------------------------------
1. Noise aditif konstan (rho_a + N(0, sigma_abs^2)) secara fisis tidak masuk
   akal untuk data yang mencakup rentang beberapa orde magnitude (rentang
   rho_a pada penelitian ini: puluhan hingga puluhan ribu Ohm.m) -- noise
   absolut yang sama akan mendominasi sinyal pada nilai rho_a kecil namun
   dapat diabaikan pada nilai rho_a besar, tidak merepresentasikan realitas
   instrumentasi.
2. Noise pada ruang log (log(rho_a) + N(0, sigma^2)) memang proporsional
   namun MENGUBAH bentuk distribusi noise dari Gaussian simetris menjadi
   log-normal skewed pada ruang linear -- tidak sesuai dengan cara noise
   instrumen dispesifikasikan (sebagai persentase simetris dari reading).

Clipping Nilai Negatif
------------------------
Untuk noise level tinggi (20%), realisasi acak N(0, 0.04) secara teoritis
dapat menghasilkan faktor (1 + noise) negatif pada ekor distribusi (meski
probabilitasnya sangat kecil, ~3e-5 untuk melebihi -5 sigma). Nilai rho_a
negatif tidak memiliki makna fisis. Modul ini melakukan clipping eksplisit
pada floor kecil positif (bukan nol, untuk menghindari log(0) pada
preprocessing selanjutnya) dan MELAPORKAN jumlah kejadian clipping secara
transparan -- lihat `add_multiplicative_gaussian_noise()`.

Parameter
---------
Lihat `config.DatasetConfig.noise_levels_percent` untuk level noise yang
digunakan penelitian ini: 0% (baseline, tanpa noise), 5%, 10%, 20%.

Kompleksitas
------------
O(N * M) untuk N sampel dan M titik AB/2 per sampel -- operasi vectorized
numpy, negligible untuk 10.000 sampel x 20 titik.

Keterbatasan
------------
1. Noise diasumsikan i.i.d. Gaussian antar titik AB/2 -- pada praktiknya,
   noise pengukuran lapangan riil dapat memiliki korelasi spasial/temporal
   (misal drift instrumen selama akuisisi), yang tidak dimodelkan di sini.
2. Level noise (5%, 10%, 20%) dipilih berdasarkan rentang spesifikasi
   instrumen resistivitymeter komersial pada umumnya, namun tidak
   dikalibrasi terhadap instrumen spesifik tertentu.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .forward_modelling import ApparentResistivityCurve

logger = logging.getLogger(__name__)

# Floor positif kecil untuk clipping nilai rho_a yang menjadi non-positif
# akibat realisasi noise ekstrem pada ekor distribusi. Dipilih sangat kecil
# (0.01 Ohm.m) relatif terhadap rentang Telford (minimum 1 Ohm.m untuk Clay)
# agar tidak mendistorsi statistik dataset secara signifikan, namun tetap
# menghindari nilai non-positif yang tidak bermakna fisis dan akan merusak
# operasi log-scale pada preprocessing/visualisasi selanjutnya.
_MIN_POSITIVE_RHO_A = 0.01


def curves_to_dataframe(
    curves: list[ApparentResistivityCurve],
) -> pd.DataFrame:
    """Mengonversi list kurva apparent resistivity menjadi DataFrame tabular.

    Parameters
    ----------
    curves : list[ApparentResistivityCurve]
        Kurva hasil forward modelling (Notebook 2).

    Returns
    -------
    pd.DataFrame
        DataFrame dengan kolom AB2_1, AB2_2, ..., AB2_n (nilai rho_a pada
        setiap titik AB/2, urut dari AB/2 terkecil ke terbesar) dan kolom
        `Lithology` (label target).

    Asumsi
    ------
    Seluruh kurva pada `curves` memiliki jumlah titik AB/2 yang SAMA dan
    PADA POSISI YANG SAMA (dijamin oleh `SurveyConfig` yang identik untuk
    seluruh forward modelling pada Notebook 2) -- tanpa asumsi ini, kolom
    AB2_i tidak akan merepresentasikan titik AB/2 yang konsisten antar baris.
    """
    if not curves:
        raise ValueError("Daftar curves tidak boleh kosong")

    n_points_reference = len(curves[0].ab2)
    ab2_reference = curves[0].ab2

    rows = []
    for curve in curves:
        if len(curve.ab2) != n_points_reference or not np.allclose(
            curve.ab2, ab2_reference
        ):
            raise ValueError(
                "Ditemukan kurva dengan titik AB/2 yang tidak konsisten -- "
                "seluruh kurva harus menggunakan SurveyConfig yang identik"
            )
        row = {
            f"AB2_{i+1}": rho_val for i, rho_val in enumerate(curve.rho_apparent)
        }
        row["Lithology"] = curve.target_lithology
        rows.append(row)

    return pd.DataFrame(rows)


@dataclass
class NoiseAdditionReport:
    """Laporan transparansi hasil penambahan noise.

    Attributes
    ----------
    noise_level_percent : float
        Level noise yang diterapkan (persen).
    n_values_clipped : int
        Jumlah nilai individual (dari total N_sampel x N_titik) yang
        di-clip karena menjadi non-positif akibat realisasi noise ekstrem.
    total_values : int
        Total jumlah nilai individual pada dataset (N_sampel x N_titik).
    clipping_rate_percent : float
        Persentase nilai yang di-clip (n_values_clipped / total_values * 100).
    """

    noise_level_percent: float
    n_values_clipped: int
    total_values: int

    @property
    def clipping_rate_percent(self) -> float:
        if self.total_values == 0:
            return 0.0
        return (self.n_values_clipped / self.total_values) * 100


def add_multiplicative_gaussian_noise(
    df: pd.DataFrame,
    noise_level_percent: float,
    rng: np.random.Generator,
    feature_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, NoiseAdditionReport]:
    """Menambahkan noise multiplikatif Gaussian pada kolom fitur apparent resistivity.

    Teori
    -----
    rho_a_noisy = rho_a * (1 + N(0, sigma^2)), sigma = noise_level_percent / 100.
    Lihat docstring modul untuk justifikasi ilmiah lengkap pemilihan model
    noise multiplikatif (bukan aditif atau log-additive).

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame hasil `curves_to_dataframe()`, dengan kolom AB2_1...AB2_n
        dan Lithology.
    noise_level_percent : float
        Level noise dalam persen (0 = tanpa noise, 5, 10, 20, dst).
    rng : np.random.Generator
        Generator angka acak (untuk reproducibility, harus diturunkan dari
        seed global yang sama dengan child seed spesifik per noise level,
        lihat Notebook 3 Bagian 4).
    feature_columns : list[str], optional
        Nama kolom fitur yang akan diberi noise. Jika None, seluruh kolom
        yang diawali "AB2_" digunakan.

    Returns
    -------
    tuple[pd.DataFrame, NoiseAdditionReport]
        DataFrame baru dengan noise ditambahkan (DataFrame asli tidak
        dimodifikasi -- fungsi ini pure/non-mutating), dan laporan transparansi
        jumlah nilai yang di-clip.

    Kompleksitas
    ------------
    O(N * M) untuk N baris dan M kolom fitur, vectorized numpy.

    Keterbatasan
    ------------
    Jika noise_level_percent = 0, fungsi ini mengembalikan copy identik dari
    input (tidak ada noise ditambahkan), namun tetap melalui pipeline yang
    sama untuk konsistensi kode (tidak ada special-casing tersembunyi).
    """
    if noise_level_percent < 0:
        raise ValueError("noise_level_percent tidak boleh negatif")

    if feature_columns is None:
        feature_columns = [col for col in df.columns if col.startswith("AB2_")]

    df_noisy = df.copy()
    sigma = noise_level_percent / 100.0

    feature_values = df[feature_columns].to_numpy(dtype=np.float64)
    noise_factors = 1.0 + rng.normal(
        loc=0.0, scale=sigma, size=feature_values.shape
    )
    noisy_values = feature_values * noise_factors

    n_clipped = int(np.sum(noisy_values < _MIN_POSITIVE_RHO_A))
    noisy_values_clipped = np.clip(noisy_values, _MIN_POSITIVE_RHO_A, None)

    df_noisy[feature_columns] = noisy_values_clipped

    report = NoiseAdditionReport(
        noise_level_percent=noise_level_percent,
        n_values_clipped=n_clipped,
        total_values=feature_values.size,
    )

    if n_clipped > 0:
        logger.warning(
            f"Noise level {noise_level_percent}%: {n_clipped} nilai "
            f"({report.clipping_rate_percent:.4f}%) di-clip karena non-positif "
            f"akibat realisasi noise ekstrem."
        )

    return df_noisy, report


def validate_dataset_balance(df: pd.DataFrame, label_column: str = "Lithology") -> None:
    """Memvalidasi bahwa dataset tetap balanced setelah seluruh pemrosesan.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset yang akan divalidasi.
    label_column : str, default "Lithology"
        Nama kolom label kelas.

    Raises
    ------
    ValueError
        Jika distribusi kelas tidak seimbang (jumlah sampel per kelas
        tidak identik).
    """
    class_counts = df[label_column].value_counts()
    if class_counts.nunique() != 1:
        raise ValueError(
            f"Dataset TIDAK balanced setelah pemrosesan! Distribusi kelas: "
            f"{class_counts.to_dict()}"
        )


def build_combined_noise_dataset(
    noise_level_dataframes: dict[float, pd.DataFrame],
) -> pd.DataFrame:
    """Menggabungkan beberapa varian dataset noise menjadi satu dataset tunggal
    dengan metadata `model_id` dan `noise_level` eksplisit.

    Tujuan Eksperimen
    ------------------
    Dataset gabungan ini digunakan untuk EKSPERIMEN TAMBAHAN (di luar eksperimen
    utama per-level-noise pada Notebook 5-6): mengevaluasi apakah algoritma ML
    dapat belajar mengklasifikasikan litologi dari data yang mencakup CAMPURAN
    berbagai kualitas noise sekaligus dalam satu training set -- pertanyaan yang
    BERBEDA dari "seberapa robust model terhadap noise level tertentu" (yang
    dijawab oleh 4 dataset terpisah pada Notebook 3).

    PENTING -- Pencegahan Group Leakage
    --------------------------------------
    Empat varian dataset noise (`dataset_noise0/5/10/20.csv`) SEMUANYA berasal
    dari model geologi dasar yang SAMA (lihat Notebook 3: setiap varian noise
    dibangkitkan dari `df_baseline` yang identik, hanya berbeda realisasi noise).
    Ini berarti baris ke-i pada keempat file MERUJUK MODEL GEOLOGI YANG SAMA
    PERSIS, hanya berbeda realisasi noise.

    Jika dataset gabungan ini di-split train-test secara naif (baris diacak
    tanpa mempertimbangkan asal-usul model geologi), maka sangat mungkin
    terjadi: varian noise-5% dari model geologi tertentu masuk ke training set,
    sementara varian noise-10% dari model geologi YANG SAMA PERSIS masuk ke
    test set. Ini adalah GROUP LEAKAGE YANG PARAH -- jauh lebih serius daripada
    risiko leakage dari sampel yang sekadar "mirip" (equivalence zone, lihat
    Notebook 1) karena baris-baris ini bukan sekadar mirip, melainkan berasal
    dari struktur bumi yang IDENTIK.

    Fungsi ini menyertakan kolom `model_id` (identik dengan index baris pada
    dataset asal, konsisten di seluruh 4 file sumber) secara EKSPLISIT pada
    output, sehingga Notebook 5 WAJIB menggunakan `GroupShuffleSplit` (bukan
    `train_test_split` biasa) dengan `groups=df["model_id"]` untuk menjamin
    seluruh baris dengan `model_id` yang sama berakhir pada sisi split yang
    sama (semua train, atau semua test -- tidak pernah terpisah).

    Parameters
    ----------
    noise_level_dataframes : dict[float, pd.DataFrame]
        Dictionary noise_level -> DataFrame (hasil `curves_to_dataframe()` atau
        `add_multiplicative_gaussian_noise()`), dengan syarat SETIAP DataFrame
        memiliki index yang konsisten (baris ke-i pada seluruh dict merujuk
        model geologi yang sama -- dijamin oleh pipeline Notebook 3 karena
        seluruh varian diturunkan dari `df_baseline` yang sama tanpa shuffle).

    Returns
    -------
    pd.DataFrame
        Dataset gabungan dengan kolom tambahan `model_id` (int, konsisten
        lintas noise level) dan `noise_level` (float), total baris =
        sum(len(df) for df in noise_level_dataframes.values()).

    Raises
    ------
    ValueError
        Jika DataFrame pada dictionary memiliki jumlah baris yang tidak
        konsisten (indikasi tidak berasal dari sumber yang sama).

    Kompleksitas
    ------------
    O(N * K) untuk N sampel per varian dan K jumlah varian noise -- operasi
    concat, negligible untuk skala penelitian ini (4 varian x 10.000 sampel).
    """
    if not noise_level_dataframes:
        raise ValueError("noise_level_dataframes tidak boleh kosong")

    row_counts = {level: len(df) for level, df in noise_level_dataframes.items()}
    if len(set(row_counts.values())) != 1:
        raise ValueError(
            f"Jumlah baris tidak konsisten antar varian noise -- ini "
            f"mengindikasikan DataFrame TIDAK berasal dari sumber model geologi "
            f"yang sama, sehingga model_id tidak valid sebagai group key: "
            f"{row_counts}"
        )

    combined_frames = []
    for noise_level, df in noise_level_dataframes.items():
        df_with_meta = df.copy().reset_index(drop=True)
        df_with_meta["model_id"] = df_with_meta.index
        df_with_meta["noise_level"] = noise_level
        combined_frames.append(df_with_meta)

    df_combined = pd.concat(combined_frames, ignore_index=True)

    n_unique_models = df_combined["model_id"].nunique()
    n_expected_models = list(row_counts.values())[0]
    if n_unique_models != n_expected_models:
        raise ValueError(
            f"Jumlah model_id unik ({n_unique_models}) tidak sesuai ekspektasi "
            f"({n_expected_models}) -- indikasi bug pada penyusunan model_id"
        )

    logger.info(
        f"Dataset gabungan dibangun: {len(df_combined)} baris total "
        f"({n_unique_models} model_id unik x {len(noise_level_dataframes)} "
        f"noise level), siap untuk split menggunakan GroupShuffleSplit."
    )

    return df_combined
