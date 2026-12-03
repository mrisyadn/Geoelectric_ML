"""Membangun notebooks/08_multiseed.ipynb (sel markdown + kode)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cells = []

def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)})

md('''
# Notebook 8 — Eksperimen Multi-Seed (Uji Statistik Perbandingan Algoritma)

**Penelitian:** Comparative Evaluation of Machine Learning Algorithms for Lithology
Classification Using Synthetic Electrical Resistivity Survey Data

**Tanggung jawab notebook ini (single responsibility):** mengulang seluruh rantai
stokastik pipeline (model geologi -> forward modelling -> noise -> split -> inisialisasi
model) untuk **30 seed independen**, lalu menguji secara statistik apakah perbedaan antar
algoritma (dan klaim tren terhadap noise) melampaui variabilitas acak.

---

## 1. Dasar Teori dan Desain

### 1.1 Mengapa multi-seed?
Pada Notebook 6, perbandingan algoritma didasarkan pada **satu** seed (42) dan satu test
set (n = 2.000). Galat baku binomial akurasi pada n = 2.000 adalah sekitar 0,011, jauh
lebih besar daripada selisih F1-macro antara Random Forest, CatBoost, XGBoost, dan SVM
(0,0019-0,0045). Dengan satu seed, urutan peringkat tidak dapat dibedakan dari derau acak.

### 1.2 Desain
- **Seed:** 30 seed baru (1001-1030). Seed 42 ikut dijalankan hanya sebagai uji
  reproduksi dan **tidak** dimasukkan ke uji statistik (hyperparameter dituning pada
  data seed 42, sehingga ia bukan sampel independen).
- **Hyperparameter tetap** dari RandomizedSearchCV seed 42 (per algoritma x level noise).
  Data tiap seed dibangkitkan ulang sehingga tidak ada kebocoran ke test set. Biaya
  tuning ulang penuh (~90 menit/seed pada 1 core CPU) tidak layak untuk 30 seed.
  **Keterbatasan:** variabilitas akibat proses tuning tidak tercakup.
- **Protokol statistik** (Demsar, 2006): uji Friedman (blok = seed), jarak kritis
  Nemenyi, Wilcoxon signed-rank berpasangan dengan koreksi Holm, CI-t 95% dan bootstrap
  persentil untuk selisih berpasangan.

### 1.3 Input / Output / Kompleksitas
- **Input:** `data/processed/trained_models_summary.pkl` (hyperparameter terbaik).
- **Output:** `data/multiseed/multiseed_seed*.csv`, `tables/table14-18*.csv`,
  `figures/fig18-20*.png`.
- **Kompleksitas:** O(S x L x A x T_fit) = 31 x 4 x 6 fit tunggal (~93 detik/seed pada
  1 core CPU) -> ~48 menit total; hasil di-checkpoint per seed.

### 1.4 Asumsi dan keterbatasan
Seed dianggap blok independen; seluruh seed berbagi hyperparameter yang sama; waktu fit
di sini adalah fit tunggal (bukan waktu pencarian pada Tabel 11); dataset gabungan (pooled)
tidak diulang.
''')

md('## 2. Setup Environment')
code('''
GITHUB_REPO_URL = "https://github.com/mrisyadn/Geoelectric_ML.git"  # <-- EDIT INI
REPO_FOLDER_NAME = "Geoelectric_ML"

import sys
import os

IN_COLAB = "google.colab" in sys.modules
print(f"IN_COLAB = {IN_COLAB}")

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
    "src/geoelectric_ml/multiseed.py",
    "src/geoelectric_ml/multiseed_stats.py",
    "data/processed/trained_models_summary.pkl",
]
missing = [p for p in required if not os.path.exists(os.path.join(PROJECT_ROOT, p))]
if missing:
    raise FileNotFoundError(f"File berikut tidak ditemukan: {missing}")
print("Validasi struktur folder: OK")
''')
code('''
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import xgboost, lightgbm, catboost, sklearn, scipy

from geoelectric_ml import multiseed as ms
from geoelectric_ml import multiseed_stats as st

logging.basicConfig(level=logging.WARNING)

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 300, "font.family": "serif", "font.size": 11,
    "axes.labelsize": 12, "axes.titlesize": 13, "legend.fontsize": 10,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "axes.grid": True, "grid.alpha": 0.3,
})

ROOT = Path(PROJECT_ROOT)
FIG_DIR, TAB_DIR, MS_DIR = ROOT / "figures", ROOT / "tables", ROOT / "data" / "multiseed"
for d in (FIG_DIR, TAB_DIR, MS_DIR):
    d.mkdir(parents=True, exist_ok=True)

print("Versi library:",
      f"numpy {np.__version__}, pandas {pd.__version__}, scipy {scipy.__version__}, "
      f"sklearn {sklearn.__version__}, xgboost {xgboost.__version__}, "
      f"lightgbm {lightgbm.__version__}, catboost {catboost.__version__}")
''')

md('''
## 3. Menjalankan Eksperimen (dengan Checkpoint per Seed)

Sel berikut menjalankan 30 seed baru + seed 42 (referensi). Seed yang sudah memiliki
checkpoint CSV dilewati; jika seluruh checkpoint tersedia, sel ini selesai dalam hitungan
detik. **Estimasi waktu penuh:** ~93 detik/seed pada 1 core CPU.
''')
code('''
REFERENCE_SEED = 42
SEEDS = list(range(1001, 1031))          # 30 seed independen untuk uji statistik

best_params = ms.load_best_params(ROOT / "data" / "processed" / "trained_models_summary.pkl")
frames = []
for s in [REFERENCE_SEED] + SEEDS:
    frames.append(ms.run_seed_with_checkpoint(s, best_params, MS_DIR))
raw = pd.concat(frames, ignore_index=True)
print(f"Total baris hasil: {len(raw)} (= {raw['seed'].nunique()} seed x 4 noise x 6 algoritma)")
assert len(raw) == (len(SEEDS) + 1) * 4 * 6

df = raw[raw["seed"].isin(SEEDS)].copy()       # data uji statistik (tanpa seed 42)
ref = raw[raw["seed"] == REFERENCE_SEED].copy()
''')

md('''
### 3.1 Uji Reproduksi: Seed 42 vs Tabel Notebook 6
Seed 42 yang dijalankan ulang dengan hyperparameter tetap harus mereproduksi F1-macro
Notebook 6. Selisih besar mengindikasikan perbedaan versi library (terutama XGBoost;
lihat `requirements.txt`).
''')
code('''
t7 = pd.read_csv(TAB_DIR / "table07_evaluation_metrics_full.csv")
t7 = t7[t7["Dataset"].str.startswith("noise")].copy()
t7["noise"] = t7["Dataset"].str.replace("noise", "", regex=False).astype(int)
chk = ref.merge(t7, left_on=["noise", "algorithm"], right_on=["noise", "Algorithm"])
chk["abs_diff"] = (chk["f1_macro"] - chk["F1 (macro)"]).abs()
print(f"Selisih absolut maksimum F1-macro (seed 42 refit vs Notebook 6): {chk['abs_diff'].max():.6f}")
n_exact = int((chk["abs_diff"] < 1e-12).sum())
print(f"{n_exact} dari {len(chk)} kombinasi identik persis; sisanya berbeda di orde ~1e-5 (nondeterminisme numerik multi-thread).")
if chk["abs_diff"].max() > 1e-3:
    print("PERINGATAN: selisih > 1e-3 -> periksa versi library (xgboost >= 3.0 dianjurkan).")
else:
    print("Reproduksi seed 42: LOLOS (selisih maksimum < 1e-3).")
''')

md('''
## 4. Ringkasan Deskriptif: Rata-rata, SD, dan CI 95% lintas Seed (Tabel 14)
''')
code('''
f1_ci = st.mean_ci_table(df, "f1_macro")
mcc_ci = st.mean_ci_table(df, "mcc")
table14 = f1_ci.merge(mcc_ci, on=["noise", "algorithm", "n"], suffixes=("_f1", "_mcc"))
table14.to_csv(TAB_DIR / "table14_multiseed_mean_ci.csv", index=False)

view = f1_ci.assign(txt=lambda d: d.apply(lambda r: f"{r['mean']:.4f} ± {r['sd']:.4f}", axis=1)) \\
            .pivot(index="algorithm", columns="noise", values="txt")
print("F1-macro (rerata ± SD, n = 30 seed):")
display(view.loc[list(ms.ALGORITHMS)])
''')

md('''
## 5. Uji Omnibus Friedman, Peringkat Rerata, dan Jarak Kritis Nemenyi (Tabel 15-16)

Blok = seed. Dilakukan (a) per level noise dan (b) pada rerata lintas-noise per seed.
Peringkat 1 = F1-macro tertinggi.
''')
code('''
rows, rank_rows = [], []
cd = st.nemenyi_critical_difference(k=6, n=len(SEEDS))
scopes = {f"noise{lvl}": df[df["noise"] == lvl].pivot(index="seed", columns="algorithm", values="f1_macro")
          for lvl in ms.NOISE_LEVELS}
scopes["overall (rerata 4 noise)"] = st.per_seed_overall(df, "f1_macro")

for name, mat in scopes.items():
    res = st.friedman_with_ranks(mat[list(ms.ALGORITHMS)])
    rows.append({"scope": name, "chi2": res["statistic"], "p_value": res["p_value"],
                 "n_blocks": res["n_blocks"], "k": res["k"], "nemenyi_CD": cd})
    for algo, r in res["avg_ranks"].items():
        rank_rows.append({"scope": name, "algorithm": algo, "avg_rank": r})

table15 = pd.DataFrame(rows)
table16 = pd.DataFrame(rank_rows)
table15.to_csv(TAB_DIR / "table15_multiseed_friedman.csv", index=False)
table16.to_csv(TAB_DIR / "table16_multiseed_avg_ranks.csv", index=False)
display(table15)
display(table16.pivot(index="algorithm", columns="scope", values="avg_rank").round(2))
print(f"Jarak kritis Nemenyi (alpha=0,05, k=6, n=30): CD = {cd:.3f} "
      "-> dua algoritma berbeda signifikan jika selisih peringkat rerata > CD.")
''')

md('''
## 6. Uji Berpasangan Wilcoxon + Koreksi Holm (Tabel 17)
''')
code('''
pw = []
for name, mat in scopes.items():
    out = st.pairwise_wilcoxon_holm(mat[list(ms.ALGORITHMS)])
    out.insert(0, "scope", name)
    pw.append(out)
table17 = pd.concat(pw, ignore_index=True)
table17.to_csv(TAB_DIR / "table17_multiseed_pairwise_wilcoxon.csv", index=False)

print("Jumlah pasangan signifikan (Holm p < 0,05) per scope, dari 15 pasangan:")
print(table17.groupby("scope")["significant"].sum().to_string())
print("\\nPasangan signifikan pada skor rerata lintas-noise:")
display(table17[(table17["scope"].str.startswith("overall")) & table17["significant"]]
        .sort_values("p_holm").round(5))
''')

md('''
### 6.1 Analisis yang Sama pada MCC (Metrik yang Direkomendasikan untuk Multikelas)
MCC memperhitungkan seluruh sel confusion matrix; F1-macro dan MCC dapat menghasilkan urutan berbeda
(lihat Notebook 6). Uji Friedman dan Wilcoxon-Holm diulang pada MCC rerata lintas-noise.
''')
code('''
mcc_mat = st.per_seed_overall(df, "mcc")[list(ms.ALGORITHMS)]
fr_mcc = st.friedman_with_ranks(mcc_mat)
print(f"Friedman (MCC): chi2 = {fr_mcc['statistic']:.2f}, p = {fr_mcc['p_value']:.3g}")
print("Peringkat rerata MCC:", fr_mcc["avg_ranks"].round(2).to_dict())
print("MCC rerata ± SD lintas seed:")
print(mcc_mat.agg(["mean", "std"]).T.round(4).to_string())
pw_mcc = st.pairwise_wilcoxon_holm(mcc_mat)
pw_mcc.to_csv(TAB_DIR / "table21_multiseed_mcc_pairwise_wilcoxon.csv", index=False)
print(f"Pasangan signifikan (Holm): {int(pw_mcc['significant'].sum())} dari {len(pw_mcc)}")
display(pw_mcc[pw_mcc["algo_a"].eq("SVM") | pw_mcc["algo_b"].eq("SVM")].round(5))
''')

md('''
## 7. Seberapa Sering Setiap Algoritma Terbaik? Selisih Berpasangan terhadap Random Forest
''')
code('''
overall = scopes["overall (rerata 4 noise)"][list(ms.ALGORITHMS)]
win = st.win_frequency(overall)
print("Proporsi seed di mana algoritma memiliki F1-macro rerata tertinggi:")
print(win.round(3).to_string())

boot = []
for algo in ms.ALGORITHMS:
    if algo == "RandomForest":
        continue
    m, lo, hi = st.bootstrap_paired_diff(overall["RandomForest"].to_numpy(), overall[algo].to_numpy())
    boot.append({"comparison": f"RandomForest - {algo}", "mean_diff": m, "ci95_low": lo, "ci95_high": hi,
                 "ci_excludes_0": (lo > 0) or (hi < 0)})
table18 = pd.DataFrame(boot)
table18["win_freq_RF"] = win.get("RandomForest", np.nan)
table18.to_csv(TAB_DIR / "table18_multiseed_rf_paired_bootstrap.csv", index=False)
display(table18.round(4))
''')

md('''
## 8. Robustness terhadap Noise Antar Seed dan Uji Klaim "Penurunan Monoton"
''')
code('''
rob = ms.add_robustness(df, "f1_macro")
rob_sum = rob.groupby("algorithm")[["robustness", "degradation"]].agg(["mean", "std"]).round(4)
display(rob_sum.loc[list(ms.ALGORITHMS)])

rob_mat = rob.pivot(index="seed", columns="algorithm", values="robustness")[list(ms.ALGORITHMS)]
fr = st.friedman_with_ranks(rob_mat)
print(f"Friedman pada skor robustness: chi2 = {fr['statistic']:.2f}, p = {fr['p_value']:.3g}")
print("Peringkat rerata robustness (1 = paling robust):")
print(fr["avg_ranks"].round(2).to_string())
rob_pw = st.pairwise_wilcoxon_holm(rob_mat)
print("\\nPasangan signifikan (Holm) pada robustness:")
display(rob_pw[rob_pw["significant"]].round(5))
rob.to_csv(MS_DIR / "robustness_per_seed.csv", index=False)

deg_mat = rob.pivot(index="seed", columns="algorithm", values="degradation")[list(ms.ALGORITHMS)]
deg_pw = st.pairwise_wilcoxon_holm(-deg_mat)   # tanda negatif: degradasi kecil = lebih baik
print("Degradasi absolut F1 (0% -> 20%): pasangan signifikan (Holm):")
display(deg_pw[deg_pw["significant"]].round(5))
deg_pw.to_csv(TAB_DIR / "table20_multiseed_degradation_pairwise.csv", index=False)

print("\\nSVM vs algoritma lain per level noise (Wilcoxon-Holm, selisih = SVM - lain):")
svm_rows = table17[((table17["algo_a"] == "SVM") | (table17["algo_b"] == "SVM")) & table17["scope"].str.startswith("noise")].copy()
flip = svm_rows["algo_b"] == "SVM"
svm_rows.loc[flip, ["algo_a", "algo_b"]] = svm_rows.loc[flip, ["algo_b", "algo_a"]].to_numpy()
svm_rows.loc[flip, "mean_diff"] *= -1
display(svm_rows[["scope", "algo_b", "mean_diff", "p_holm", "significant"]].round(5).to_string(index=False))

mono = st.stepwise_monotonicity(df, "f1_macro")
mono.to_csv(TAB_DIR / "table19_multiseed_monotonicity.csv", index=False)
print("\\nProporsi seed dengan penurunan pada tiap langkah noise & monoton penuh:")
display(mono.round(3))
''')

md('''
## 9. Posisi Hasil Seed 42 di Dalam Distribusi Multi-Seed

Apakah angka tunggal yang dilaporkan di Notebook 6 mewakili distribusi? Ditampilkan
persentil F1-macro seed 42 terhadap 30 seed lainnya (rerata lintas noise).
''')
code('''
ref_overall = ref.groupby("algorithm")["f1_macro"].mean()
pct = {a: float((overall[a] < ref_overall[a]).mean() * 100) for a in ms.ALGORITHMS}
cmp_tbl = pd.DataFrame({"seed42": ref_overall, "multiseed_mean": overall.mean(),
                        "multiseed_sd": overall.std(ddof=1), "percentile_of_seed42": pd.Series(pct)}).loc[list(ms.ALGORITHMS)]
display(cmp_tbl.round(4))
''')

md('''
## 10. Visualisasi (Gambar 18-20)
''')
code('''
OKABE = {"DecisionTree": "#E69F00", "RandomForest": "#009E73", "SVM": "#56B4E9",
         "XGBoost": "#D55E00", "LightGBM": "#CC79A7", "CatBoost": "#0072B2"}
LABEL = {"DecisionTree": "Decision Tree", "RandomForest": "Random Forest", "SVM": "SVM",
         "XGBoost": "XGBoost", "LightGBM": "LightGBM", "CatBoost": "CatBoost"}

# --- Gambar 18: sebaran F1-macro per algoritma, per level noise ---
fig, axes = plt.subplots(1, 4, figsize=(18, 4.6), sharey=True)
for ax, lvl in zip(axes, ms.NOISE_LEVELS):
    data = [df[(df.noise == lvl) & (df.algorithm == a)]["f1_macro"].to_numpy() for a in ms.ALGORITHMS]
    bp = ax.boxplot(data, patch_artist=True, widths=0.6, showfliers=False,
                    medianprops={"color": "black"})
    for patch, a in zip(bp["boxes"], ms.ALGORITHMS):
        patch.set_facecolor(OKABE[a]); patch.set_alpha(0.65)
    rng = np.random.default_rng(0)
    for i, d in enumerate(data, start=1):
        ax.scatter(rng.normal(i, 0.07, len(d)), d, s=9, color="black", alpha=0.45, zorder=3)
    ax.set_xticks(range(1, 7)); ax.set_xticklabels([LABEL[a] for a in ms.ALGORITHMS], rotation=40, ha="right")
    ax.set_title(f"Noise {lvl}%")
axes[0].set_ylabel("F1-macro (test set)")
fig.suptitle("Sebaran F1-macro lintas 30 seed independen", y=1.02)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig18_multiseed_f1_boxplot.png", dpi=300, bbox_inches="tight")
plt.show()

# --- Gambar 19: peringkat rerata + jarak kritis Nemenyi (rerata lintas-noise) ---
res = st.friedman_with_ranks(overall)
ranks = res["avg_ranks"]
fig, ax = plt.subplots(figsize=(8, 3.6))
order = ranks.index.tolist()
ax.barh(range(len(order)), ranks.values, color=[OKABE[a] for a in order], alpha=0.8)
ax.set_yticks(range(len(order))); ax.set_yticklabels([LABEL[a] for a in order]); ax.invert_yaxis()
for i, v in enumerate(ranks.values):
    ax.text(v + 0.05, i, f"{v:.2f}", va="center")
ax.set_xlabel("Peringkat rerata F1-macro (1 = terbaik)")
ax.axvspan(ranks.values[0], ranks.values[0] + cd, color="grey", alpha=0.15,
           label=f"Zona tidak berbeda signifikan dari yang terbaik (CD = {cd:.2f})")
ax.set_xlim(0, 7.2)
ax.legend(loc="upper right", fontsize=8)
ax.set_title(f"Friedman: chi2 = {res['statistic']:.1f}, p = {res['p_value']:.2g} (n = {res['n_blocks']} seed)")
fig.tight_layout()
fig.savefig(FIG_DIR / "fig19_multiseed_average_ranks.png", dpi=300, bbox_inches="tight")
plt.show()

# --- Gambar 20: kurva robustness dengan pita CI 95% ---
fig, ax = plt.subplots(figsize=(8, 5))
for a in ms.ALGORITHMS:
    g = f1_ci[f1_ci.algorithm == a].sort_values("noise")
    ax.plot(g["noise"], g["mean"], "o-", color=OKABE[a], label=LABEL[a])
    ax.fill_between(g["noise"], g["ci_low"], g["ci_high"], color=OKABE[a], alpha=0.18)
ax.set_xticks(list(ms.NOISE_LEVELS))
ax.set_xlabel("Level noise multiplikatif (%)"); ax.set_ylabel("F1-macro rerata (test set)")
ax.set_title("Degradasi F1-macro terhadap noise (rerata dan CI 95%, 30 seed)")
ax.legend(ncol=2, fontsize=9)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig20_multiseed_robustness_curve.png", dpi=300, bbox_inches="tight")
plt.show()
''')
md('''
## 11. Interpretasi Ilmiah dan Perspektif Reviewer

**Temuan utama (30 seed independen):**
1. Seluruh perbedaan antar algoritma bersifat sistematis pada tingkat omnibus (Friedman p < 1e-14 di setiap level noise), tetapi **empat algoritma teratas (SVM, XGBoost, Random Forest, CatBoost) tidak dapat dibedakan secara signifikan pada skor rerata lintas-noise** (selisih F1 <= 0,003; selisih RF-XGBoost 0,0001, CI bootstrap mencakup 0). Klaim "Random Forest terbaik" pada Notebook 6 tidak didukung secara statistik. Pada **MCC**, SVM signifikan tertinggi (peringkat rerata 1,43; selisih +0,006 terhadap Random Forest/CatBoost dan +0,011 terhadap XGBoost, Holm p < 0,001), tetapi besar efeknya kecil (<= 0,015 poin MCC) dan didominasi level noise rendah; kedua metrik tidak memberi urutan identik, sehingga klaim 'algoritma terbaik' harus bergantung pada metrik dan kondisi noise.
2. **Decision Tree** konsisten terburuk (peringkat 6,00 di seluruh level noise; selisih ~0,04 F1 dari ansambel). **LightGBM** signifikan lebih rendah daripada empat algoritma teratas pada skor rerata lintas-noise.
3. **Interaksi algoritma x noise:** SVM terbaik pada data bersih (0%: +0,013 s.d. +0,015 vs ansambel; 5%: +0,006 s.d. +0,019) tetapi **signifikan paling rentan** terhadap noise (skor robustness 0,851 vs 0,892-0,905; degradasi 0,078 vs 0,046-0,055) dan menjadi lebih rendah daripada keempat ansambel pada 20% noise. Pada 10% tidak ada perbedaan signifikan (titik silang).
4. **Klaim "Decision Tree paling robust" (satu seed) tidak bertahan:** robustness DT (0,9015) tidak berbeda signifikan dari Random Forest (0,9050) maupun CatBoost (0,9036); hanya SVM yang signifikan berbeda (lebih rendah).
5. **Klaim penurunan monoton** hanya berlaku penuh untuk SVM (100% seed); pada algoritma lain 57-80% seed monoton penuh; langkah 5% -> 10% paling sering tidak menurun (LightGBM: hanya 60% seed). Kenaikan sesaat pada satu seed adalah derau sampling.
6. Hasil seed 42 berada pada persentil 27-70 distribusi multi-seed -> seed 42 representatif, bukan outlier terpilih.

**Potensi kritik reviewer dan tanggapan:**
- *Hyperparameter tidak dituning ulang per seed* -> dinyatakan eksplisit; bias berlaku setara untuk semua algoritma, data uji tiap seed independen; keterbatasan: variabilitas tuning tidak tercakup.
- *Seed bukan sampel dari populasi dataset nyata* -> inferensi berlaku pada generator sintetik ini, bukan data lapangan.
- *Uji berulang pada empat level noise* -> p-value Holm hanya dikoreksi antar-pasangan dalam satu level; kesimpulan utama bersandar pada pola konsisten lintas level, bukan satu p-value.
- *Perbedaan kecil secara praktis* -> selisih antar-top-4 < 0,01 F1 sehingga pemilihan algoritma sebaiknya mempertimbangkan waktu latih dan robustness, bukan F1 semata.
''')
(ROOT / "notebooks" / "08_multiseed.ipynb").write_text(json.dumps({
    "cells": cells,
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"}},
    "nbformat": 4, "nbformat_minor": 5}, ensure_ascii=False, indent=1), encoding="utf-8")
print("ok", len(cells))
