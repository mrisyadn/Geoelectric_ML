"""Membangun notebooks/09_error_analysis.ipynb (sel markdown + kode)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cells = []

def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)})

md('''
# Notebook 9 — Analisis Galat Pasca-Hoc (Sumber Kesalahan & Kekokohan Temuan SHAP)

**Penelitian:** Comparative Evaluation of Machine Learning Algorithms for Lithology
Classification Using Synthetic Electrical Resistivity Survey Data

**Tanggung jawab notebook ini (single responsibility):** menguji secara kuantitatif
*mengapa* model salah mengklasifikasi dan apakah kesimpulan SHAP (dominasi titik AB/2 besar)
kokoh terhadap struktur generator data. Notebook ini **tidak** melatih ulang model utama.

---

## 1. Dasar Teori dan Pertanyaan

### 1.1 Tiga pertanyaan audit
1. **Apakah tumpang tindih resistivitas lapisan target menjelaskan kesalahan dominan?**
   Tumpang tindih *rentang* (Tabel 1) tidak sama dengan tumpang tindih *distribusi*.
   Koefisien tumpang tindih OVL = sum_i min(p_i, q_i) pada histogram log10(rho) mengukur
   porsi massa probabilitas yang dipakai bersama dua litologi (OVL = 0 terpisah,
   1 identik). Akurasi Bayes dua-kelas (prior sama) adalah batas atas keterpisahan
   *hanya dari rho lapisan target*.
2. **Apakah kesalahan "Andesite -> Granite" berasal dari lapisan dalam acak?**
   Pada generator, lapisan ke-3 adalah litologi lain yang dipilih acak. Jika kurva VES
   didominasi lapisan dalam bernilai tinggi (mis. Granite), kurva target Andesite akan
   menyerupai kurva target Granite. Diuji dengan laju salah-prediksi per litologi lapisan ke-3.
3. **Apakah dominasi AB/2 besar (SHAP) berlaku untuk semua jumlah lapisan?**
   Diuji dengan permutation importance (penurunan F1-macro) per subset jumlah lapisan.

### 1.2 Input / Output / Kompleksitas
- **Input:** `data/raw/geological_models.pkl`, `data/processed/dataset_noise0.csv`,
  `data/processed/trained_models_summary.pkl` (hyperparameter RF).
- **Output:** `tables/table22-25*.csv`, `figures/fig21_permutation_importance_by_layers.png`.
- **Kompleksitas:** 5 fit RF (CV out-of-fold) + 4 fit RF x 20 fitur x 10 pengulangan
  permutasi; < 3 menit pada 2 core CPU.

### 1.3 Asumsi dan keterbatasan (penting untuk reviewer)
- **Eksploratori pasca-hoc**: seed 42, noise 0%, satu algoritma (Random Forest). Tidak ada
  koreksi perbandingan ganda; hasil bersifat penjelasan, bukan uji hipotesis konfirmatori.
- Prediksi out-of-fold memakai CV 5-fold yang tidak dikelompokkan per model geologi; setiap
  model geologi hanya muncul sekali sehingga tidak ada kebocoran antar-sampel pada dataset
  utama (lihat Bab 4.4 untuk "soft leakage" yang lebih halus).
- OVL bergantung pada lebar bin; sensitivitas diuji pada 0,025 dan 0,05 dekade.
''')

md('## 2. Setup Environment')
code('''
GITHUB_REPO_URL = "https://github.com/mrisyadn/Geoelectric_ML.git"  # <-- EDIT INI
REPO_FOLDER_NAME = "Geoelectric_ML"

import sys
import os

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    os.chdir("/content")
    if not os.path.isdir(REPO_FOLDER_NAME):
        if os.system(f"git clone {GITHUB_REPO_URL}") != 0:
            raise RuntimeError("git clone gagal. Periksa URL repositori (publik, diakhiri '.git').")
    else:
        os.system(f"cd {REPO_FOLDER_NAME} && git pull")
    PROJECT_ROOT = f"/content/{REPO_FOLDER_NAME}"
else:
    PROJECT_ROOT = ".."

required = [
    "src/geoelectric_ml/error_analysis.py",
    "data/raw/geological_models.pkl",
    "data/processed/dataset_noise0.csv",
    "data/processed/trained_models_summary.pkl",
]
missing = [p for p in required if not os.path.exists(os.path.join(PROJECT_ROOT, p))]
if missing:
    raise FileNotFoundError(f"File berikut tidak ditemukan: {missing}")
print("Validasi struktur folder: OK")
''')
code('''
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from geoelectric_ml import error_analysis as ea
from geoelectric_ml import multiseed as ms

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 300, "font.family": "serif", "font.size": 11,
    "axes.labelsize": 12, "axes.titlesize": 13, "legend.fontsize": 10,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "axes.grid": True, "grid.alpha": 0.3,
})
ROOT = Path(PROJECT_ROOT)
FIG_DIR, TAB_DIR = ROOT / "figures", ROOT / "tables"
SEED = 42
CLASSES = ["Clay", "Sand", "Sandstone", "Andesite", "Granite"]
print("numpy", np.__version__, "| pandas", pd.__version__, "| sklearn", sklearn.__version__)
''')

md('''
## 3. Data dan Metadata Model Geologi

Urutan baris `dataset_noise0.csv` identik dengan urutan `geological_models.pkl`
(diverifikasi di bawah), sehingga metadata struktur (jumlah lapisan, litologi lapisan ke-3,
resistivitas lapisan target) dapat dipasangkan per sampel.
''')
code('''
with open(ROOT / "data/raw/geological_models.pkl", "rb") as fh:
    models = pickle.load(fh)
df = pd.read_csv(ROOT / "data/processed/dataset_noise0.csv")
feat_cols = [c for c in df.columns if c.startswith("AB2_")]
y = df["Lithology"].to_numpy()

assert len(models) == len(df)
assert (y == np.array([m.target_lithology for m in models])).all(), "urutan tidak cocok"

def clean(label: str) -> str:
    return label.split(" (")[0]

meta = pd.DataFrame({
    "y": y,
    "n_layers": [m.n_layers for m in models],
    "layer3": [clean(m.layer_labels[2]) if m.n_layers >= 3 else "none" for m in models],
    "log_rho_target": [np.log10(m.resistivities[1]) for m in models],
})
print(meta["n_layers"].value_counts().sort_index().to_string())
print(pd.crosstab(meta["y"], meta["n_layers"]).to_string())
''')

md('''
## 4. Tumpang Tindih Distribusi Resistivitas Target (OVL)

**Interpretasi:** OVL tinggi berarti rho lapisan target saja tidak cukup membedakan dua
litologi. Jika pasangan yang paling sering tertukar *tidak* memiliki OVL tinggi, penyebab
kesalahan harus dicari di luar rho lapisan target.
''')
code('''
tabs = []
for bw in (0.025, 0.05):
    t = ea.pairwise_overlap_coefficient(
        meta.rename(columns={"y": "label", "log_rho_target": "log_rho"}),
        CLASSES, bin_width=bw,
    )
    t["bin_width"] = bw
    tabs.append(t)
ovl = pd.concat(tabs, ignore_index=True)
ovl_wide = (ovl.pivot_table(index=["class_a", "class_b"], columns="bin_width",
                            values=["ovl", "bayes_pair_accuracy"])
            .round(3))
ovl_wide.columns = [f"{a}_bw{b}" for a, b in ovl_wide.columns]
ovl_wide = ovl_wide.sort_values("ovl_bw0.025", ascending=False).reset_index()
ovl_wide.to_csv(TAB_DIR / "table22_target_resistivity_overlap.csv", index=False)
print(ovl_wide.to_string(index=False))
''')

md('''
## 5. Prediksi Out-of-Fold dan Laju Salah-Prediksi per Litologi Lapisan ke-3

Random Forest dengan hyperparameter terbaik (noise 0%, seed 42), CV 5-fold stratified.
Metrik utama: untuk kelas benar X, proporsi sampel yang diprediksi sebagai Granite,
dikelompokkan menurut litologi lapisan ke-3 (atau "none" untuk model 2-lapis).
''')
code('''
best = ms.load_best_params(ROOT / "data/processed/trained_models_summary.pkl")
rf = ms.make_estimator("RandomForest", best[("noise0", "RandomForest")], SEED)
rf.set_params(n_jobs=1)
pipe = make_pipeline(StandardScaler(), rf)
meta["pred"] = ea.out_of_fold_predictions(pipe, df[feat_cols].to_numpy(), y, n_splits=5, seed=SEED)
oof_acc = float((meta["pred"] == meta["y"]).mean())
print(f"Akurasi out-of-fold RF (noise 0%): {oof_acc:.4f}")

rows = []
for true_c in ("Sand", "Sandstone", "Andesite"):
    by_l3 = ea.rate_by_group(meta, true_c, "Granite", "layer3").assign(grouping="layer3")
    by_nl = ea.rate_by_group(meta, true_c, "Granite", "n_layers").assign(grouping="n_layers")
    for part in (by_l3, by_nl):
        part.insert(0, "true_class", true_c)
        part["predicted_class"] = "Granite"
        rows.append(part)
rate = pd.concat(rows, ignore_index=True)
rate["rate"] = rate["rate"].round(4)
rate["group"] = rate["group"].astype(str)
rate.to_csv(TAB_DIR / "table23_misclassification_to_granite_by_structure.csv", index=False)
print(rate.to_string(index=False))
''')
code('''
# Ringkasan: kesalahan Andesite -> kelas lain, keseluruhan dan saat lapisan ke-3 = Granite
and_ = meta[meta["y"] == "Andesite"]
print("Andesite -> prediksi (seluruh sampel):")
print(and_["pred"].value_counts(normalize=True).round(3).to_string())
print("\\nAndesite dengan lapisan ke-3 = Granite -> prediksi:")
print(and_[and_["layer3"] == "Granite"]["pred"].value_counts(normalize=True).round(3).to_string())
print("\\nAndesite dengan lapisan ke-3 != Granite (n_layers>=3) -> prediksi:")
sub = and_[(and_["layer3"] != "Granite") & (and_["n_layers"] >= 3)]
print(sub["pred"].value_counts(normalize=True).round(3).to_string())
''')

code('''
# Diagnostik tambahan: Andesite -> Granite menurut resistivitas lapisan target itu sendiri
# (kuartil global log10 rho target Andesite) dan jumlah lapisan.
a = meta[meta["y"] == "Andesite"].copy()
edges = np.quantile(a["log_rho_target"], [0, 0.25, 0.5, 0.75, 1.0])
a["rho_quartile"] = pd.cut(a["log_rho_target"], edges, labels=["Q1 (terendah)", "Q2", "Q3", "Q4 (tertinggi)"],
                           include_lowest=True)
rows = []
for (nl, q), d in a.groupby(["n_layers", "rho_quartile"], observed=True):
    rows.append({"n_layers": nl, "rho_quartile": str(q), "n": len(d),
                 "mean_log10_rho": round(float(d["log_rho_target"].mean()), 3),
                 "rate_to_granite": round(float((d["pred"] == "Granite").mean()), 4),
                 "rate_correct": round(float((d["pred"] == "Andesite").mean()), 4)})
q_tab = pd.DataFrame(rows)
q_tab.to_csv(TAB_DIR / "table25_andesite_errors_by_target_resistivity.csv", index=False)
print(q_tab.to_string(index=False))
''')

md('''
## 6. Permutation Importance per Jumlah Lapisan

Importance = penurunan rerata F1-macro uji setelah satu fitur (titik AB/2) diacak
(10 pengulangan). Dihitung terpisah untuk model 2-lapis, 3-lapis, 4-lapis, dan semua
model (80/20 stratified; scaler fit pada train subset). Subset memiliki jumlah sampel
berbeda (~3.300 each), sehingga nilai absolut antar subset tidak sepenuhnya sebanding;
yang dibandingkan adalah **pola** terhadap AB/2.
''')
code('''
factory = lambda: ms.make_estimator("RandomForest", best[("noise0", "RandomForest")], SEED).set_params(n_jobs=2)
X_df = df[feat_cols]
subsets = {
    "2 lapis": (meta["n_layers"] == 2).to_numpy(),
    "3 lapis": (meta["n_layers"] == 3).to_numpy(),
    "4 lapis": (meta["n_layers"] == 4).to_numpy(),
    "Semua": np.ones(len(df), dtype=bool),
}
imp = {k: ea.permutation_importance_by_subset(factory, X_df, y, m, n_repeats=10, seed=SEED)
       for k, m in subsets.items()}
imp_df = pd.DataFrame(imp).loc[feat_cols]
imp_df.index.name = "feature"
out = imp_df.round(5).reset_index()
out.to_csv(TAB_DIR / "table24_permutation_importance_by_layers.csv", index=False)

summ = []
for k in imp_df.columns:
    s = imp_df[k]
    summ.append({"subset": k, "top1": s.idxmax(), "top3": ", ".join(s.sort_values(ascending=False).index[:3]),
                 "share_AB2_11_20": round(float(s.iloc[10:].clip(lower=0).sum() / s.clip(lower=0).sum()), 3)})
summ = pd.DataFrame(summ)
print(summ.to_string(index=False))
''')
code('''
fig, ax = plt.subplots(figsize=(8.5, 4.8))
x = np.arange(1, len(feat_cols) + 1)
styles = {"2 lapis": ("o", "-"), "3 lapis": ("s", "--"), "4 lapis": ("^", "-."), "Semua": ("D", ":")}
for k, (mk, ls) in styles.items():
    ax.plot(x, imp_df[k].to_numpy(), marker=mk, linestyle=ls, label=k, linewidth=1.6, markersize=5)
ax.set_xticks(x)
ax.set_xlabel("Indeks titik pengukuran AB/2 (1 = 1,5 m ... 20 = 150 m)")
ax.set_ylabel("Permutation importance (penurunan F1-macro)")
ax.legend(title="Subset model", frameon=True)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig21_permutation_importance_by_layers.png", dpi=300, bbox_inches="tight")
plt.show()
''')

md('''
## 7. Interpretasi dan Perspektif Reviewer

**Temuan yang harus dibaca bersama tabel di atas (diisi dari output sel):**
- *Tabel 22:* pasangan dengan OVL tertinggi (Sand-Sandstone, Sandstone-Andesite) **bukan**
  pasangan Andesite-Granite (OVL jauh lebih rendah). Tumpang tindih rho target saja tidak
  menjelaskan dominasi kesalahan Andesite -> Granite.
- *Tabel 23:* laju Andesite -> Granite sangat bergantung pada litologi lapisan ke-3 dan
  jumlah lapisan: kesalahan terkonsentrasi pada model dengan lapisan dalam bernilai tinggi.
  Ini menunjukkan sumber kesalahan adalah **variabel pengganggu (nuisance) dari struktur
  generator**, bukan keterbatasan algoritma.
- *Tabel 25:* pada setiap jumlah lapisan, laju Andesite -> Granite meningkat tajam menurut
  rho lapisan target Andesite sendiri (ekor atas Andesite berbatasan dengan Granite).
  Jadi ada **dua mekanisme yang bekerja bersama**: (i) ekor resistivitas tinggi Andesite dan
  (ii) lapisan dalam Granite pada model 3-/4-lapis; OVL pasangan (target saja) menaksir
  terlalu rendah karena kurva dari struktur berbeda saling menyerupai (non-uniqueness).
- *Tabel 24 / Gambar 21:* pola importance per jumlah lapisan menunjukkan apakah dominasi
  AB/2 besar berlaku universal atau bergantung pada struktur.

**Potensi kritik reviewer dan perbaikan:**
1. *"Analisis ini post-hoc."* — Benar; dilabeli eksploratori. Perbaikan: uji konfirmatori
   dengan generator ablasi (lapisan ke-3 dikunci / tanpa lapisan dalam acak).
2. *"Satu seed dan satu algoritma."* — Benar; arah temuan cukup jelas, tetapi besaran
   perlu diulang pada multi-seed sebagai pengembangan.
3. *"Label bergantung struktur generator."* — Justru temuan utama: pada data sintetik
   berlabel lapisan target, lapisan dalam acak menjadi pengganggu yang realistis sekaligus
   keterbatasan yang harus diakui.
''')

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "notebooks" / "09_error_analysis.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("written", out, len(cells), "cells")
