"""Membangun notebooks/10_ablation_analysis.ipynb (sel markdown + kode)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cells = []

def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)})

md('''
# Notebook 10 — Analisis Ablasi Generator (Uji Interventif Lapisan Dalam, Multi-Seed)

**Penelitian:** Comparative Evaluation of Machine Learning Algorithms for Lithology
Classification Using Synthetic Electrical Resistivity Survey Data

**Tanggung jawab notebook ini (single responsibility):** menganalisis hasil ablasi
generator (komputasi dijalankan oleh `scripts/run_ablation.py`; hasil per seed di
`data/ablation/`) untuk menguji secara **interventif** hipotesis Notebook 9 bahwa lapisan
dalam acak adalah variabel pengganggu yang membatasi akurasi dan memicu kesalahan
Andesite -> Granite.

---

## 1. Dasar Teori dan Hipotesis

Notebook 9 bersifat **korelasional** (laju salah per litologi lapisan ke-3). Ablasi
mengubah generator secara terkontrol lalu mengulang seluruh rantai data -> split ->
latih -> uji pada 30 seed independen:

| Varian | Struktur | Isi lapisan dalam |
|---|---|---|
| `baseline` | 2-4 lapisan (acak) | acak (litologi lain / basement) |
| `no_deep` | 2 lapisan | **dihilangkan** (target = half-space) |
| `locked_deep` | 3 lapisan | **dikunci**: half-space 5.000 Ohm.m |
| `random_deep_3` | 3 lapisan | acak (litologi lain) — kontrol struktur |

**Hipotesis (dinyatakan sebelum melihat hasil):**
- H1: `no_deep` dan `locked_deep` menaikkan F1-macro dibanding `baseline`.
- H2: kedua varian itu menurunkan laju kesalahan Andesite -> Granite.
- H3: `locked_deep` > `random_deep_3` (pada struktur 3-lapis yang sama), sehingga yang
  menurunkan kinerja adalah **keacakan isi** lapisan dalam, bukan sekadar jumlah lapisan.

**Uji statistik:** selisih berpasangan per seed (blok = seed; seed yang sama membangkitkan
set data berbeda antar varian, tetapi variansi antar-seed dikontrol lewat pasangan), Wilcoxon
signed-rank + koreksi Holm antar-algoritma dalam satu varian, dan bootstrap persentil 95%.

### 1.1 Input / Output / Kompleksitas
- **Input:** `data/ablation/ablation_seed*.csv` (30 berkas), hasil `ablation.py`.
- **Output:** `tables/table26-30*.csv`, `figures/fig22-23*.png`.
- **Kompleksitas analisis:** O(V x A x n), detik. Komputasi ablasi: ~3 menit/seed (2 core CPU).

### 1.2 Asumsi dan keterbatasan (penting untuk reviewer)
- Hiperparameter dari tuning seed 42 pada **baseline** (tidak dituning ulang untuk varian):
  menguntungkan baseline, jadi perbaikan pada varian cenderung **diremehkan** (konservatif).
- Varian berbeda dimensi masalah (jumlah lapisan); F1 antar varian mengukur *kesulitan relatif
  masalah*, bukan keunggulan model.
- Nilai kunci 5.000 Ohm.m adalah pilihan desain (rerata geometrik rentang basement).
- Hanya noise 0%; tidak ada klaim tentang ketahanan terhadap noise.
- Hasil berlaku untuk generator sintetik 1D ini; tidak mengklaim kinerja pada data lapangan.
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

required = ["src/geoelectric_ml/ablation.py", "src/geoelectric_ml/ablation_stats.py", "data/ablation"]
missing = [p for p in required if not os.path.exists(os.path.join(PROJECT_ROOT, p))]
if missing:
    raise FileNotFoundError(f"File berikut tidak ditemukan: {missing}")
print("Validasi struktur folder: OK")
''')
code('''
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy
import sklearn

from geoelectric_ml import ablation as ab
from geoelectric_ml import ablation_stats as st
from geoelectric_ml import multiseed as ms

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 300, "font.family": "serif", "font.size": 11,
    "axes.labelsize": 12, "axes.titlesize": 13, "legend.fontsize": 10,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "axes.grid": True, "grid.alpha": 0.3,
})
ROOT = Path(PROJECT_ROOT)
FIG_DIR, TAB_DIR = ROOT / "figures", ROOT / "tables"
CLASSES = ["Clay", "Sand", "Sandstone", "Andesite", "Granite"]
print("numpy", np.__version__, "| pandas", pd.__version__, "| scipy", scipy.__version__, "| sklearn", sklearn.__version__)
''')

md('''
## 3. Muat Hasil Ablasi dan Validasi Kelengkapan

Kelengkapan dicek: 30 seed x 4 varian x 6 algoritma = 720 baris (noise 0%). Notebook ini
berhenti bila ada kombinasi yang hilang agar tidak ada analisis atas data parsial.
''')
code('''
files = sorted((ROOT / "data" / "ablation").glob("ablation_seed*.csv"))
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df = df[df["noise"] == 0].copy()
n_seeds = df["seed"].nunique()
print(f"{len(files)} berkas, {n_seeds} seed, {len(df)} baris")
expected = n_seeds * len(ab.VARIANTS) * len(ms.ALGORITHMS)
assert len(df) == expected, f"baris {len(df)} != {expected} (kombinasi hilang)"
assert n_seeds == 30, f"hanya {n_seeds} seed; jalankan scripts/run_ablation.py sampai 30 seed"
assert set(df["variant"]) == set(ab.VARIANTS)
print(df.groupby("variant")["seed"].nunique().to_string())
''')

md('''
## 4. Kinerja per Varian (Tabel 26)

F1-macro rerata lintas 30 seed per varian dan algoritma, dengan SD dan CI-95% (distribusi t).
''')
code('''
f1_sum = st.summarize_by_variant(df, "f1_macro")
t26 = f1_sum.copy()
t26["mean_sd"] = t26.apply(lambda r: f"{r['mean']:.4f} ± {r['sd']:.4f}", axis=1)
t26.round(5).to_csv(TAB_DIR / "table26_ablation_f1_by_variant.csv", index=False)
wide26 = f1_sum.pivot(index="algorithm", columns="variant", values="mean")[list(ab.VARIANTS)]
wide26.loc["Rerata 6 algoritma"] = wide26.mean()
print(wide26.round(4).to_string())
''')

md('''
## 5. Selisih Berpasangan terhadap Baseline (Tabel 27) — Uji H1 (dan H3)

Selisih F1-macro (varian - baseline) per seed, CI bootstrap, Wilcoxon + Holm.
H3 diuji terpisah: `locked_deep` vs `random_deep_3` (struktur 3-lapis yang sama).
''')
code('''
t27 = st.paired_vs_baseline(df, "f1_macro", baseline="baseline")
t27.round(6).to_csv(TAB_DIR / "table27_ablation_paired_f1_vs_baseline.csv", index=False)
print(t27.round(4).to_string(index=False))

# H3: locked_deep vs random_deep_3 (struktur sama), memakai fungsi yang sama dengan baseline=random_deep_3
sub = df[df["variant"].isin(["locked_deep", "random_deep_3"])]
h3 = st.paired_vs_baseline(sub, "f1_macro", baseline="random_deep_3")
h3.round(6).to_csv(TAB_DIR / "table27b_ablation_locked_vs_random3_f1.csv", index=False)
print("\\nH3: locked_deep - random_deep_3")
print(h3.round(4).to_string(index=False))
''')

md('''
## 6. Kesalahan Andesite -> Granite (Tabel 28) — Uji H2

Laju = proporsi sampel uji Andesite yang diprediksi Granite (CM per seed per algoritma).
''')
code('''
ag_sum = st.summarize_by_variant(df, "andesite_to_granite")
ag_sum.round(5).to_csv(TAB_DIR / "table28_ablation_andesite_to_granite.csv", index=False)
wide28 = ag_sum.pivot(index="algorithm", columns="variant", values="mean")[list(ab.VARIANTS)]
wide28.loc["Rerata 6 algoritma"] = wide28.mean()
print(wide28.round(4).to_string())

t28b = st.paired_vs_baseline(df, "andesite_to_granite", baseline="baseline")
t28b.round(6).to_csv(TAB_DIR / "table28b_ablation_andesite_to_granite_paired.csv", index=False)
print("\\nSelisih berpasangan vs baseline (negatif = kesalahan berkurang)")
print(t28b.round(4).to_string(index=False))
h2b = st.paired_vs_baseline(df[df["variant"].isin(["locked_deep", "random_deep_3"])],
                            "andesite_to_granite", baseline="random_deep_3")
print("\\nlocked_deep - random_deep_3")
print(h2b.round(4).to_string(index=False))
h2b.round(6).to_csv(TAB_DIR / "table28c_ablation_andesite_to_granite_locked_vs_random3.csv", index=False)
''')

md('''
### 6.1 Uji gabungan (rerata 6 algoritma per seed)

Keenam algoritma memakai data dan split yang sama pada tiap seed, sehingga bukan replikasi independen.
Uji gabungan memakai rerata lintas algoritma per (seed, varian) sebagai satu unit (n = 30).
''')
code('''
pooled = st.pool_algorithms(df, ["f1_macro", "mcc", "andesite_to_granite"])
rows = []
for metric in ("f1_macro", "mcc", "andesite_to_granite"):
    for base, vs in (("baseline", None), ("random_deep_3", ["locked_deep"])):
        sub = pooled if vs is None else pooled[pooled["variant"].isin(vs + [base])]
        res = st.paired_vs_baseline(sub, metric, baseline=base)
        res.insert(0, "metric", metric)
        res.insert(1, "reference", base)
        rows.append(res)
t27c = pd.concat(rows, ignore_index=True).drop(columns=["p_holm"])
t27c.round(6).to_csv(TAB_DIR / "table27c_ablation_pooled_paired.csv", index=False)
print(t27c.round(4).to_string(index=False))
''')

md('''
## 7. Recall per Kelas (Tabel 29) dan Stabilitas Peringkat Algoritma (Tabel 30)

Recall per kelas dirata-rata lintas seed dan 6 algoritma. Peringkat algoritma (1 = terbaik)
per varian menunjukkan apakah **kesimpulan perbandingan algoritma** bergantung pada generator.
''')
code('''
rec = st.mean_recall_table(df, CLASSES)[CLASSES]
rec.round(4).reset_index().to_csv(TAB_DIR / "table29_ablation_recall_by_class.csv", index=False)
print(rec.round(3).to_string())

rk = st.rank_stability(df, "f1_macro")[list(ab.VARIANTS)]
rk.round(3).reset_index().to_csv(TAB_DIR / "table30_ablation_rank_stability.csv", index=False)
print("\\nRata-rata peringkat F1-macro (1 = terbaik):")
print(rk.round(2).to_string())
from scipy.stats import spearmanr
for v in ab.VARIANTS[1:]:
    rho, p = spearmanr(rk["baseline"], rk[v])
    print(f"Spearman peringkat baseline vs {v}: rho={rho:.2f} (p={p:.3f})")
''')

md('''
## 8. Visualisasi

Gambar 22: (a) F1-macro per varian (titik = seed, garis = rerata), (b) laju Andesite -> Granite.
Gambar 23: recall per kelas per varian (peta panas).
''')
code('''
COLORS = {"baseline": "#0072B2", "no_deep": "#009E73", "locked_deep": "#E69F00", "random_deep_3": "#CC79A7"}
LABELS = {"baseline": "Baseline\\n(2–4 lapisan)", "no_deep": "Tanpa lapisan dalam\\n(2 lapisan)",
          "locked_deep": "Lapisan dalam dikunci\\n(3 lapisan)", "random_deep_3": "Lapisan dalam acak\\n(3 lapisan)"}
per_seed = df.groupby(["seed", "variant"])[["f1_macro", "andesite_to_granite"]].mean().reset_index()

fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
rng = np.random.default_rng(0)
for ax, col, ylabel, tag in zip(
    axes, ["f1_macro", "andesite_to_granite"],
    ["F1-macro (rerata 6 algoritma)", "Laju Andesite → Granite (rerata 6 algoritma)"], ["(a)", "(b)"],
):
    for j, v in enumerate(ab.VARIANTS):
        y = per_seed.loc[per_seed["variant"] == v, col].to_numpy()
        ax.scatter(j + rng.uniform(-0.15, 0.15, len(y)), y, s=14, alpha=0.55, color=COLORS[v], edgecolor="none")
        ax.hlines(y.mean(), j - 0.28, j + 0.28, color="black", linewidth=2)
    ax.set_xticks(range(len(ab.VARIANTS)))
    ax.set_xticklabels([LABELS[v] for v in ab.VARIANTS], fontsize=8.5)
    ax.set_ylabel(ylabel)
    ax.set_title(f"{tag}", loc="left", fontweight="bold")
fig.tight_layout()
fig.savefig(FIG_DIR / "fig22_ablation_f1_and_andesite_granite.png", dpi=300, bbox_inches="tight")
plt.show()
''')
code('''
fig, ax = plt.subplots(figsize=(8.0, 3.8))
im = ax.imshow(rec.to_numpy(), cmap="viridis", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(CLASSES)))
ax.set_xticklabels(CLASSES, fontsize=9)
ax.set_yticks(range(len(rec)))
ax.set_yticklabels([LABELS[v].replace("\\n", " ") for v in rec.index], fontsize=9)
for i in range(rec.shape[0]):
    for j in range(rec.shape[1]):
        val = rec.iloc[i, j]
        ax.text(j, i, f"{val:.2f}", ha="center", va="center", color="white" if val < 0.6 else "black", fontsize=10)
ax.grid(False)
ax.set_xlabel("Kelas sebenarnya")
cb = fig.colorbar(im, ax=ax)
cb.set_label("Recall (rerata seed & algoritma)", fontsize=10)
fig.tight_layout()
fig.savefig(FIG_DIR / "fig23_ablation_recall_by_class.png", dpi=300, bbox_inches="tight")
plt.show()
''')

md('''
## 9. Interpretasi dan Perspektif Reviewer

### 9.1 Ringkasan hasil (30 seed, noise 0%; angka rinci di Tabel 26–30 dan naskah Bagian 3.8)

| Hipotesis | Hasil | Status |
|---|---|---|
| H1: `no_deep` dan `locked_deep` menaikkan F1-macro | `no_deep` +0,177 (30/30 seed, semua algoritma); `locked_deep` **−0,029** | Didukung hanya untuk `no_deep` |
| H2: keduanya menurunkan laju Andesite→Granite | `no_deep` 0,314→0,148; `locked_deep` 0,314→0,266; galat *berpindah* (recall Granite 0,726→0,541) | Didukung (dengan catatan perpindahan galat) |
| H3: `locked_deep` > `random_deep_3` | `locked_deep` **lebih rendah** 0,030 (30/30 seed) | **Tidak didukung** |

Kontrol `random_deep_3` tidak berbeda dari `baseline` (selisih F1 +0,001; p = 0,58).

### 9.2 Perspektif reviewer
- **Kelebihan:** intervensi terkontrol pada generator, 30 seed, uji berpasangan dengan koreksi Holm, kontrol struktur (`random_deep_3`), pelaporan hipotesis yang ditolak.
- **Kelemahan/kritik yang mungkin:** (1) satu nilai kunci (5.000 Ω·m) berada di bagian atas rentang Andesite dan bagian bawah rentang Granite sehingga dapat mengurangi kontras target-lapisan dalam; (2) `random_deep_3` membatasi litologi lapisan dalam ≠ target sehingga identitasnya informatif secara eksklusi; (3) `no_deep` mengubah kelas masalah (target = half-space); (4) hiperparameter tidak dituning ulang per varian; (5) hanya noise 0%; (6) hipotesis tidak didaftarkan sebelumnya dan hasil sementara 21 seed sempat dilihat.
- **Perbaikan yang disarankan:** variasikan nilai kunci (mis. 50, 500, 5.000, 50.000 Ω·m), tambahkan varian `random_deep_3` tanpa batasan ≠ target, ulangi pada noise 5–20%, dan tuning ulang per varian (validasi silang bersarang).

''')

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "notebooks" / "10_ablation_analysis.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("written", out, len(cells), "cells")
