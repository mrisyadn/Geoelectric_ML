# Geoelectric_ML

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24774815.svg)](https://doi.org/10.5281/zenodo.24774815)

**Comparative Evaluation of Machine Learning Algorithms for Lithology Classification Using Synthetic Electrical Resistivity Survey Data**

*(Perbandingan Algoritma Machine Learning untuk Klasifikasi Litologi Berdasarkan Data Geolistrik Sintetik)*

---

## Ringkasan Penelitian

Repositori ini berisi pipeline penelitian lengkap dan reproducible untuk
mengevaluasi performa berbagai algoritma Machine Learning (Decision Tree,
Random Forest, SVM, XGBoost, LightGBM, CatBoost) dalam mengklasifikasikan
litologi (Clay, Sand, Sandstone, Andesite, Granite) berdasarkan kurva
apparent resistivity hasil forward modelling VES 1D sintetik (skema
Schlumberger).

Seluruh dataset dibangkitkan secara sintetik menggunakan forward modelling
berbasis rentang resistivitas Telford et al. (1990), **bukan** berasal dari
survei lapangan riil. Evaluasi mencakup akurasi klasifikasi, ketahanan
terhadap noise, efisiensi komputasi, dan interpretabilitas model melalui
Explainable AI (SHAP).

## Status Penelitian

| Notebook | Deskripsi | Status |
|---|---|---|
| `01_generate_model.ipynb` | Generate Synthetic Geological Model | ✅ Selesai |
| `02_forward_model.ipynb` | Forward Modelling VES 1D | ✅ Selesai |
| `03_generate_dataset.ipynb` | Dataset Generator (+ noise variants) | ✅ Selesai |
| `04_preprocessing.ipynb` | Train-test split, standardization | ✅ Selesai |
| `05_machine_learning.ipynb` | Training & hyperparameter tuning | ✅ Selesai |
| `06_evaluation.ipynb` | Evaluasi metrik & visualisasi | ✅ Selesai |
| `07_explainability.ipynb` | Explainable AI (SHAP) | ✅ Selesai |
| `08_multiseed.ipynb` | Eksperimen multi-seed (30 seed) + uji statistik (Friedman, Wilcoxon-Holm, bootstrap) | ✅ Selesai |
| `09_error_analysis.ipynb` | Analisis galat pasca-hoc: tumpang tindih distribusi, kesalahan per struktur lapisan, permutation importance per jumlah lapisan (eksploratori, seed 42) | ✅ Selesai |
| `10_ablation_analysis.ipynb` | Analisis ablasi generator (lapisan dalam dihilangkan / dikunci / acak) pada 30 seed; komputasi: `scripts/run_ablation.py` | ✅ Selesai |
| `11_field_transfer_ilorin.ipynb` | Uji transfer tanpa label ke 85 VES Schlumberger terbuka (Ilorin, Nigeria; Raji & Abdulkadir, 2020): pergeseran domain dan konsistensi algoritma, **bukan akurasi** | ✅ Selesai |
| `12_ablation_noise_analysis.ipynb` | Analisis ablasi generator pada noise 5/10/20% (30 seed) terhadap hipotesis N1-N4 yang di-hash (`docs/prereg_ablation_noise.md`); komputasi: `scripts/run_ablation_noise.py` | ✅ Selesai |

**Seluruh pipeline penelitian (Notebook 1-12) telah selesai, tervalidasi, dan siap
digunakan sebagai basis penulisan manuskrip.**

> **Catatan reproducibility:** hasil seed 42 direproduksi persis dengan `xgboost` 3.4.1
> (XGBoost 2.1.4 memberi F1-macro berbeda hingga 0,009). Notebook 8 memakai
> scikit-learn 1.9.1, XGBoost 3.4.1, LightGBM 4.7.0, CatBoost 1.2.10. Hasil per-seed
> tersimpan di `data/multiseed/`; jalankan ulang lewat `python scripts/run_multiseed.py`.
> Ablasi: `PYTHONPATH=src python scripts/run_ablation.py $(seq 1001 1030)` (~2,5-3 menit/seed pada
> 2 core; hasil per-seed di `data/ablation/`, proses dapat dilanjutkan karena memakai checkpoint).
> **Gambar versi Inggris** (untuk naskah Inggris) dibuat tanpa menyalin kode plotting:
> `src/geoelectric_ml/figure_i18n.py` memasang *hook* `savefig` yang menerjemahkan teks gambar
> memakai kamus `i18n_figures_en.json` dan menyimpannya di `figures/en/`
> (`python scripts/run_notebooks_en.py <notebook...>` pada salinan kerja proyek). Gambar Indonesia di
> `figures/` tidak diubah.

## Desain Eksperimen

Penelitian ini memiliki **dua eksperimen**:

1. **Eksperimen utama (robustness)**: 4 dataset terpisah per level noise (0%,
   5%, 10%, 20%), masing-masing di-split dan dievaluasi independen. Menjawab
   pertanyaan "seberapa robust algoritma X pada kualitas data noise level Y".
2. **Eksperimen tambahan (generalisasi campuran noise)**: 1 dataset gabungan
   lintas seluruh level noise (40.000 baris = 10.000 model geologi x 4 level
   noise), di-split menggunakan `GroupShuffleSplit` berbasis `model_id` untuk
   mencegah **group leakage** (karena 4 realisasi noise dari model geologi yang
   sama tidak boleh terpisah ke train dan test). Menjawab pertanyaan "dapatkah
   ML belajar dari campuran berbagai kualitas noise sekaligus".

## Model Terlatih Berukuran Besar

File `data/processed/trained_models_all.pkl` (~450 MB, berisi seluruh objek
model dari Notebook 5) **tidak di-commit ke Git** karena ukurannya melebihi
batas praktis GitHub. Repositori ini hanya menyertakan
`data/processed/trained_models_summary.pkl` (~0.1 MB) yang berisi seluruh
metrik evaluasi (skor CV, waktu training, hyperparameter) tanpa bobot model —
cukup untuk mereproduksi seluruh tabel dan figur pada Notebook 6.

*(Jika model penuh diperlukan untuk reproduce SHAP pada model tertentu di
Notebook 7: isi dengan link Google Drive/Zenodo setelah upload manual.)*

## Struktur Repositori

```
Geoelectric_ML/
├── notebooks/              # 12 notebook, single-responsibility per notebook
├── src/geoelectric_ml/     # Package Python inti (logic reproducible)
│   ├── config.py           # Konfigurasi terpusat (rentang Telford, seed, dll)
│   └── ...                 # generator model, forward modelling, ML, evaluasi, SHAP, ablasi
├── src/tests/              # Unit test (pytest)
├── scripts/                # Eksperimen multi-seed/ablasi, pembangun notebook, set_placeholders.py
├── data/
│   ├── raw/                # Model geologi sintetik dan kurva apparent resistivity (Notebook 1-2)
│   ├── processed/          # Dataset CSV siap ML, termasuk variasi noise (Notebook 3-4)
│   ├── multiseed/          # Hasil per-seed eksperimen utama (30 seed)
│   ├── ablation/           # Hasil per-seed ablasi generator (tanpa noise)
│   ├── ablation_noise/     # Hasil per-seed ablasi pada noise 5/10/20%
│   └── field/              # Keluaran uji transfer Ilorin; data mentah tidak disertakan (lihat README_SOURCE.md)
├── figures/                # Figur publikasi (300 dpi); figures/en/ = versi Inggris
├── tables/                 # Tabel hasil (CSV, siap manuskrip)
├── docs/                   # Panduan GitHub/Zenodo dan protokol hipotesis ablasi
├── CITATION.cff            # Metadata sitasi (tombol "Cite this repository" di GitHub)
├── .zenodo.json            # Metadata arsip Zenodo
├── requirements.txt
└── LICENSE
```

## Cara Reproduce (Google Colab — direkomendasikan)

Untuk panduan lengkap step-by-step (membuat repo, push, konfigurasi Colab), lihat
[`docs/GITHUB_SETUP_GUIDE.md`](docs/GITHUB_SETUP_GUIDE.md).

Ringkasan:

1. Buka [Google Colab](https://colab.research.google.com).
2. Clone repositori ini di sel pertama notebook:
   ```python
   !git clone https://github.com/mrisyadn/Geoelectric_ML.git
   %cd Geoelectric_ML
   !pip install -r requirements.txt -q
   ```
3. Jalankan notebook secara berurutan mulai dari `01_generate_model.ipynb`.
   Setiap notebook memiliki tanggung jawab tunggal (single responsibility)
   dan bergantung pada output notebook sebelumnya.

## Cara Reproduce (Lokal)

```bash
git clone https://github.com/mrisyadn/Geoelectric_ML.git
cd Geoelectric_ML
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
pytest src/tests/ -v       # verifikasi seluruh unit test lolos
jupyter notebook notebooks/01_generate_model.ipynb
```

## Reproducibility

- **Random seed global**: 42 (`src/geoelectric_ml/config.py::GLOBAL_RANDOM_SEED`),
  digunakan konsisten di seluruh pipeline (NumPy, scikit-learn, XGBoost,
  LightGBM, CatBoost).
- **Versi library**: lihat `requirements.txt`. Setiap notebook juga mencetak
  versi library aktual yang digunakan pada sel "Reproducibility Log" di
  bagian akhir.
- **Unit test**: `src/tests/` memvalidasi properti ilmiah kritis (rentang
  resistivitas fisis, reproducibility, validitas struktural model).

## Dasar Ilmiah & Sitasi Utama

- Telford, W. M., Geldart, L. P., & Sheriff, R. E. (1990). *Applied
  Geophysics* (2nd ed.). Cambridge University Press.
- Loke, M. H. (2004). *Tutorial: 2-D and 3-D Electrical Imaging Surveys*.
  Geotomo Software.
- Reynolds, J. M. (2011). *An Introduction to Applied and Environmental
  Geophysics* (2nd ed.). Wiley-Blackwell.
- Koefoed, O. (1979). *Geosounding Principles 1: Resistivity Sounding
  Measurements*. Elsevier.
- Ghosh, D. P. (1971). The application of linear filter theory to the
  direct interpretation of geoelectrical resistivity sounding
  measurements. *Geophysical Prospecting*, 19(2), 192–217.
- Guptasarma, D., & Singh, B. (1997). New digital linear filters for
  Hankel J0 and J1 transforms. *Geophysical Prospecting*, 45(5), 745–762.
- Gradshteyn, I. S., & Ryzhik, I. M. (2007). *Table of Integrals, Series,
  and Products* (7th ed.). Academic Press.
- Rücker, C., Günther, T., & Wagner, F. M. (2017). pyGIMLi: An open-source
  library for modelling and inversion in geophysics. *Computers &
  Geosciences*, 109, 106–123.
- Loke, M. H. (2004). *Tutorial: 2-D and 3-D Electrical Imaging Surveys*.
  Geotomo Software. *(dirujuk dua kali: rentang resistivitas & model noise)*
- Aizebeokhai, A. P., Olayinka, A. I., & Singh, V. S. (2010). Application of
  3D geoelectrical resistivity imaging for foundation studies. *International
  Journal of Physical Sciences*, 5(6), 621–632.
- Kaufman, S., Rosset, S., & Perlich, C. (2012). Leakage in data mining:
  Formulation, detection, and avoidance. *ACM Transactions on Knowledge
  Discovery from Data*, 6(4), 1–21.
- Hsu, C. W., Chang, C. C., & Lin, C. J. (2003). *A Practical Guide to
  Support Vector Classification*. National Taiwan University.
- Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
- Cortes, C., & Vapnik, V. (1995). Support-Vector Networks. *Machine
  Learning*, 20(3), 273–297.
- Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System.
  *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge
  Discovery and Data Mining*.
- Ke, G., et al. (2017). LightGBM: A Highly Efficient Gradient Boosting
  Decision Tree. *Advances in Neural Information Processing Systems*, 30.
- Prokhorenkova, L., et al. (2018). CatBoost: unbiased boosting with
  categorical features. *Advances in Neural Information Processing
  Systems*, 31.
- Bergstra, J., & Bengio, Y. (2012). Random Search for Hyper-Parameter
  Optimization. *Journal of Machine Learning Research*, 13, 281–305.
- Cohen, J. (1960). A coefficient of agreement for nominal scales.
  *Educational and Psychological Measurement*, 20(1), 37–46.
- Chicco, D., & Jurman, G. (2020). The advantages of the Matthews
  correlation coefficient (MCC) over F1 score and accuracy in binary
  classification evaluation. *BMC Genomics*, 21(1), 6.
- Lundberg, S. M., & Lee, S. I. (2017). A Unified Approach to Interpreting
  Model Predictions. *Advances in Neural Information Processing Systems*, 30.
- Lundberg, S. M., et al. (2020). From local explanations to global
  understanding with explainable AI for trees. *Nature Machine
  Intelligence*, 2(1), 56–67.

Daftar pustaka lengkap akan tersedia pada naskah terkait setelah dipublikasikan.

## Lisensi

Kode: MIT License (lihat `LICENSE`). Silakan digunakan/dimodifikasi untuk
tujuan riset dan pendidikan dengan tetap mencantumkan atribusi.

## Sitasi Penelitian Ini

Jika Anda menggunakan kode, dataset sintetik, atau metodologi dari repositori ini, mohon
disitasi memakai `CITATION.cff` (tombol "Cite this repository" di GitHub) atau DOI arsip
Zenodo setelah tersedia. Sitasi naskah akan dilengkapi setelah dipublikasikan.

## Kontak

Muhammad Risyad Naufal, Department of Physics, Faculty of Mathematics and Natural Sciences, Universitas Sriwijaya, Jl. Palembang-Prabumulih Km. 32, Indralaya, South Sumatra 30662, Indonesia. (naufalrisyad218@gmail.com, nuafal@unsri.ac.id)
