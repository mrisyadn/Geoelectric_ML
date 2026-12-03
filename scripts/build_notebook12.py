"""Membangun notebooks/12_ablation_noise_analysis.ipynb (sel markdown + kode)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(True)})


md('''
# Notebook 12 — Ablasi Generator terhadap Noise (5, 10, 20%), Multi-Seed

**Penelitian:** Comparative Evaluation of Machine Learning Algorithms for Lithology
Classification Using Synthetic Electrical Resistivity Survey Data

**Tanggung jawab notebook ini (single responsibility):** menguji apakah kesimpulan ablasi lapisan dalam
(Notebook 10; noise 0%) bertahan, melemah, atau berbalik ketika noise pengukuran ditambahkan.
Komputasi dijalankan oleh `scripts/run_ablation_noise.py` (hasil per seed di `data/ablation_noise/`);
noise 0% dibaca dari `data/ablation/`.

---

## 1. Dasar Teori dan Hipotesis

Noise multiplikatif Gaussian menutupi sinyal lapisan dalam (efek lapisan dalam pada kurva VES kecil
dan berada pada AB/2 besar). Jika lapisan dalam acak merupakan pengganggu utama pada noise 0%, maka
noise yang menutupi sinyal tersebut semestinya **mengecilkan** keuntungan menghilangkan atau
mengunci lapisan dalam. Hipotesis ditulis dan di-hash sebelum data noise dibangkitkan
(`docs/prereg_ablation_noise.md`; SHA-256 dicatat di naskah). **Status jujur:** hipotesis ditulis
setelah hasil noise 0% diketahui sehingga bersifat terinformasi, bukan registrasi buta.

| Kode | Hipotesis (arah ditetapkan sebelumnya) | Kriteria keputusan |
|---|---|---|
| N1 | Kenaikan F1 `no_deep` terhadap `baseline` mengecil: efek(20%) < efek(0%) | CI bootstrap selisih-dari-selisih (pooled, n = 30) tidak memuat 0 |
| N2 | Pergeseran galat `locked_deep` (recall Granite turun, Granite→Andesite naik) ada pada 5 dan 10%, melemah pada 20% | CI pooled tidak memuat 0 pada 5 dan 10% untuk kedua metrik; melemah = \\|efek(20%)\\| < \\|efek(5%)\\| |
| N3 | `locked_deep` tidak lebih baik daripada `random_deep_3` pada semua level noise | CI pooled selisih F1 tidak berada seluruhnya di atas 0 pada semua level |
| N4 | Peringkat algoritma stabil: Spearman (varian vs `baseline`) >= 0,7 | Semua 9 koefisien (3 varian x 3 level noise) >= 0,7 |

**Uji statistik:** selisih berpasangan per seed pada rerata 6 algoritma (n = 30), bootstrap persentil 95%
(10.000), Wilcoxon signed-rank; tingkat algoritma memakai koreksi Holm antar-6 algoritma (alpha = 0,05).

### 1.1 Input / Output / Kompleksitas
- **Input:** `data/ablation/ablation_seed*.csv` (noise 0%), `data/ablation_noise/ablation_seed*.csv` (5/10/20%).
- **Output:** `tables/table35-40*.csv`, `figures/fig28-29*.png`.
- **Kompleksitas analisis:** O(V x N x A x n) (detik). Komputasi: sekitar 5,4 menit per seed (2 core CPU).

### 1.2 Asumsi dan keterbatasan (penting untuk reviewer)
- Hiperparameter tetap dari tuning seed 42 **per level noise** pada dataset baseline; tidak dituning ulang
  per varian (menguntungkan baseline, jadi perbaikan varian cenderung diremehkan).
- Nilai kunci 5.000 Ω·m (`locked_deep`) berada di bagian atas rentang Andesite dan bagian bawah rentang Granite.
- `random_deep_3` membatasi litologi lapisan dalam ≠ target (label dengan eksklusi).
- Noise multiplikatif Gaussian relatif identik pada semua AB/2; noise lapangan nyata dapat berstruktur.
- Hanya generator 1D sintetik; tidak ada klaim tentang data lapangan.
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

required = ["src/geoelectric_ml/ablation.py", "src/geoelectric_ml/ablation_stats.py",
            "data/ablation", "data/ablation_noise", "docs/prereg_ablation_noise.md"]
missing = [p for p in required if not os.path.exists(os.path.join(PROJECT_ROOT, p))]
if missing:
    raise FileNotFoundError(f"File berikut tidak ditemukan: {missing}")
print("Validasi struktur folder: OK")
''')
code('''
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy
import sklearn
from scipy.stats import spearmanr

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
NOISES = (0, 5, 10, 20)
VARS = list(ab.VARIANTS)
print("numpy", np.__version__, "| pandas", pd.__version__, "| scipy", scipy.__version__, "| sklearn", sklearn.__version__)
print("SHA-256 hipotesis:", hashlib.sha256((ROOT / "docs" / "prereg_ablation_noise.md").read_bytes()).hexdigest())
''')

md('''
## 3. Muat Hasil dan Validasi Kelengkapan

30 seed x 4 varian x 4 level noise x 6 algoritma = 2.880 baris. Notebook berhenti bila ada kombinasi hilang.
''')
code('''
f0 = sorted((ROOT / "data" / "ablation").glob("ablation_seed*.csv"))
fn = sorted((ROOT / "data" / "ablation_noise").glob("ablation_seed*.csv"))
df0 = pd.concat([pd.read_csv(f) for f in f0], ignore_index=True)
df0 = df0[df0["noise"] == 0]
dfn = pd.concat([pd.read_csv(f) for f in fn], ignore_index=True)
df = pd.concat([df0, dfn], ignore_index=True)
n_seeds = df["seed"].nunique()
print(f"{len(f0)} + {len(fn)} berkas | {n_seeds} seed | {len(df)} baris")
expected = n_seeds * len(VARS) * len(NOISES) * len(ms.ALGORITHMS)
assert n_seeds == 30, f"hanya {n_seeds} seed; jalankan scripts/run_ablation_noise.py sampai 30 seed"
assert len(df) == expected, f"baris {len(df)} != {expected} (kombinasi hilang)"
assert set(df["noise"]) == set(NOISES) and set(df["variant"]) == set(VARS)
# Validasi reproduksi: baseline pada noise > 0 identik dengan eksperimen multi-seed
ms_all = pd.concat([pd.read_csv(f) for f in sorted((ROOT / "data" / "multiseed").glob("multiseed_seed*.csv"))])
chk = ms_all.merge(df[df["variant"] == "baseline"], on=["seed", "noise", "algorithm"], suffixes=("_ms", "_ab"))
print("Baseline vs multi-seed: n =", len(chk), "| maks |dF1| =", float((chk.f1_macro_ms - chk.f1_macro_ab).abs().max()))
assert (chk.f1_macro_ms - chk.f1_macro_ab).abs().max() < 1e-12
''')

md('''
## 4. Kinerja per Varian dan Level Noise (Tabel 35)

F1-macro rerata lintas 30 seed (SD dan CI-t 95%) per varian, level noise, dan algoritma, ditambah rerata 6 algoritma.
''')
code('''
parts = []
for lvl in NOISES:
    g = df[df["noise"] == lvl]
    s = st.summarize_by_variant(g, "f1_macro")
    s.insert(0, "noise", lvl)
    pooled_g = st.pool_algorithms(g, ["f1_macro"])
    sp = st.summarize_by_variant(pooled_g, "f1_macro")
    sp.insert(0, "noise", lvl)
    parts += [s, sp]
t35 = pd.concat(parts, ignore_index=True)
t35.round(8).to_csv(TAB_DIR / "table35_ablation_noise_f1_by_variant.csv", index=False)
pooled_tab = t35[t35["algorithm"] == "Mean of algorithms"].pivot(index="variant", columns="noise", values="mean")
pooled_tab = pooled_tab.loc[VARS, list(NOISES)]
print("F1-macro rerata 6 algoritma, 30 seed:")
print(pooled_tab.round(4).to_string())
''')

md('''
## 5. Kontras Berpasangan per Level Noise (Tabel 36-37)

Tabel 36: rerata 6 algoritma per seed (n = 30) untuk F1, MCC, recall Granite, dan laju salah Granite→Andesite
dan Andesite→Granite. Tabel 37: tingkat algoritma untuk F1 (Holm antar 6 algoritma).
''')
code('''
CONTRASTS = [("no_deep", "baseline"), ("locked_deep", "baseline"), ("random_deep_3", "baseline"),
             ("locked_deep", "random_deep_3")]
METRICS = ["f1_macro", "mcc", "recall_Granite", "granite_to_andesite", "andesite_to_granite"]
t36 = st.pooled_contrast_by_noise(df, METRICS, CONTRASTS, n_boot=10_000)
t36.round(8).to_csv(TAB_DIR / "table36_ablation_noise_pooled_contrasts.csv", index=False)
show = t36[t36["metric"] == "f1_macro"].copy()
show["kontras"] = show["variant"] + " - " + show["reference"]
print(show.pivot(index="kontras", columns="noise", values="mean_diff").round(4).to_string())

rows = []
for lvl in NOISES:
    g = df[df["noise"] == lvl]
    a = st.paired_vs_baseline(g, "f1_macro", baseline="baseline")
    a.insert(0, "noise", lvl); a.insert(1, "reference", "baseline")
    sub = g[g["variant"].isin(["locked_deep", "random_deep_3"])]
    b = st.paired_vs_baseline(sub, "f1_macro", baseline="random_deep_3")
    b.insert(0, "noise", lvl); b.insert(1, "reference", "random_deep_3")
    rows += [a, b]
t37 = pd.concat(rows, ignore_index=True)
t37.round(8).to_csv(TAB_DIR / "table37_ablation_noise_algorithm_contrasts_f1.csv", index=False)
print()
print("Kombinasi algoritma x kontras x noise dengan Holm < 0,05 dan arah positif/negatif:")
sig = t37[t37["p_holm"] < 0.05]
print(sig.groupby(["reference", "variant", "noise"]).agg(n_sig=("algorithm", "count"),
      arah_positif=("mean_diff", lambda x: int((x > 0).sum()))).to_string())
''')

md('''
## 6. Atenuasi Efek terhadap Noise (Tabel 38) — Uji N1 dan N2

Selisih-dari-selisih per seed (pooled 6 algoritma): efek pada level noise tertentu dikurangi efek pada pembanding.
''')
code('''
rows = []
def add(metric, variant, ref, na, nb):
    r = st.did_across_noise(df, metric, variant, ref, na, nb, n_boot=10_000)
    rows.append({"metric": metric, "variant": variant, "reference": ref, "noise_a": na, "noise_b": nb, **r})
for na in (5, 10, 20):
    add("f1_macro", "no_deep", "baseline", na, 0)
for na in (10, 20):
    add("recall_Granite", "locked_deep", "baseline", na, 5)
    add("granite_to_andesite", "locked_deep", "baseline", na, 5)
t38 = pd.DataFrame(rows)
t38.round(8).to_csv(TAB_DIR / "table38_ablation_noise_attenuation.csv", index=False)
print(t38.round(4).to_string(index=False))
''')

md('''
## 7. Stabilitas Peringkat Algoritma (Tabel 39) — Uji N4
''')
code('''
rk_rows, rho_rows = [], []
for lvl in NOISES:
    rk = st.rank_stability(df[df["noise"] == lvl], "f1_macro")[VARS]
    for algo, r in rk.iterrows():
        rk_rows.append({"noise": lvl, "algorithm": algo, **r.round(6).to_dict()})
    for v in VARS[1:]:
        rho, p = spearmanr(rk["baseline"], rk[v])
        rho_rows.append({"noise": lvl, "variant": v, "spearman_vs_baseline": float(rho), "p": float(p)})
t39 = pd.DataFrame(rho_rows)
t39.round(8).to_csv(TAB_DIR / "table39_ablation_noise_rank_stability.csv", index=False)
pd.DataFrame(rk_rows).to_csv(TAB_DIR / "table39b_ablation_noise_mean_ranks.csv", index=False)
print(t39.pivot(index="variant", columns="noise", values="spearman_vs_baseline").round(2).to_string())
''')

md('''
## 8. Verdict Hipotesis (Tabel 40)

Kriteria diterapkan secara terprogram persis seperti ditulis sebelum data noise dibangkitkan
(`docs/prereg_ablation_noise.md`). Hasil tidak disaring.
''')
code('''
def row36(metric, variant, ref, lvl):
    return t36[(t36.metric == metric) & (t36.variant == variant) & (t36.reference == ref) & (t36.noise == lvl)].iloc[0]

verdicts = []
# N1
n1 = t38[(t38.metric == "f1_macro") & (t38.variant == "no_deep") & (t38.noise_a == 20)].iloc[0]
ok1 = (n1.effect_a < n1.effect_b) and (n1.ci_high < 0)
verdicts.append({"hipotesis": "N1", "terdukung": bool(ok1),
                 "bukti": f"efek F1 no_deep: 0% = {n1.effect_b:.3f}, 20% = {n1.effect_a:.3f}; DiD = {n1.did:.3f} "
                          f"[{n1.ci_low:.3f}, {n1.ci_high:.3f}]"})
# N2
parts, ok2 = [], True
for lvl in (5, 10):
    r1, r2 = row36("recall_Granite", "locked_deep", "baseline", lvl), row36("granite_to_andesite", "locked_deep", "baseline", lvl)
    c = (r1.ci_high < 0) and (r2.ci_low > 0)
    ok2 &= c
    parts.append(f"{lvl}%: recall Granite {r1.mean_diff:+.3f} [{r1.ci_low:.3f}, {r1.ci_high:.3f}], "
                 f"G->A {r2.mean_diff:+.3f} [{r2.ci_low:.3f}, {r2.ci_high:.3f}]")
r20 = row36("recall_Granite", "locked_deep", "baseline", 20)
r5 = row36("recall_Granite", "locked_deep", "baseline", 5)
weaker = abs(r20.mean_diff) < abs(r5.mean_diff)
parts.append(f"20%: recall Granite {r20.mean_diff:+.3f}; melemah vs 5%: {weaker}")
verdicts.append({"hipotesis": "N2", "terdukung": bool(ok2 and weaker), "bukti": " | ".join(parts)})
# N3
parts, ok3 = [], True
for lvl in (5, 10, 20):
    r = row36("f1_macro", "locked_deep", "random_deep_3", lvl)
    ok3 &= not (r.ci_low > 0)
    parts.append(f"{lvl}%: {r.mean_diff:+.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}]")
verdicts.append({"hipotesis": "N3", "terdukung": bool(ok3), "bukti": " | ".join(parts)})
# N4
sub4 = t39[t39.noise.isin([5, 10, 20])]
ok4 = bool((sub4.spearman_vs_baseline >= 0.7).all())
verdicts.append({"hipotesis": "N4", "terdukung": ok4,
                 "bukti": f"Spearman min = {sub4.spearman_vs_baseline.min():.2f}, maks = {sub4.spearman_vs_baseline.max():.2f} (9 nilai)"})
t40 = pd.DataFrame(verdicts)
t40.to_csv(TAB_DIR / "table40_ablation_noise_hypothesis_verdicts.csv", index=False)
for v in verdicts:
    print(f"{v['hipotesis']}: {'TERDUKUNG' if v['terdukung'] else 'TIDAK TERDUKUNG'} -- {v['bukti']}")
''')

md('''
## 9. Visualisasi

Gambar 28: (a) F1-macro (rerata 6 algoritma, 30 seed) vs level noise per varian (pita = CI-t 95%);
(b) efek varian terhadap `baseline` pada tiap level noise (CI bootstrap 95%).
Gambar 29: recall Granite (a) dan laju Granite→Andesite (b), Andesite→Granite (c) per varian dan level noise.
''')
code('''
COLORS = {"baseline": "#0072B2", "no_deep": "#009E73", "locked_deep": "#E69F00", "random_deep_3": "#CC79A7"}
NAMES = {"baseline": "Baseline (2–4 lapisan)", "no_deep": "Tanpa lapisan dalam (2 lapisan)",
         "locked_deep": "Lapisan dalam dikunci (3 lapisan)", "random_deep_3": "Lapisan dalam acak (3 lapisan)"}
pooled = t35[t35["algorithm"] == "Mean of algorithms"]

fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
ax = axes[0]
for v in VARS:
    s = pooled[pooled["variant"] == v].sort_values("noise")
    ax.plot(s["noise"], s["mean"], marker="o", color=COLORS[v], label=NAMES[v])
    ax.fill_between(s["noise"], s["ci_low"], s["ci_high"], color=COLORS[v], alpha=0.2)
ax.set_xticks(NOISES); ax.set_xlabel("Level noise (%)"); ax.set_ylabel("F1-macro (rerata 6 algoritma)")
ax.set_title("(a)", loc="left", fontweight="bold"); ax.legend(loc="upper right", fontsize=8.5)
ax = axes[1]
f1c = t36[(t36["metric"] == "f1_macro") & (t36["reference"] == "baseline")]
for k, v in enumerate(["no_deep", "locked_deep", "random_deep_3"]):
    s = f1c[f1c["variant"] == v].sort_values("noise")
    x = np.array(NOISES) + (k - 1) * 0.6
    ax.errorbar(x, s["mean_diff"], yerr=[s["mean_diff"] - s["ci_low"], s["ci_high"] - s["mean_diff"]],
                marker="s", capsize=3, color=COLORS[v], label=NAMES[v])
ax.axhline(0, color="black", lw=1)
ax.set_xticks(NOISES); ax.set_xlabel("Level noise (%)"); ax.set_ylabel("Selisih F1-macro terhadap baseline")
ax.set_title("(b)", loc="left", fontweight="bold"); ax.legend(loc="center right", fontsize=8.5)
fig.tight_layout(); fig.savefig(FIG_DIR / "fig28_ablation_noise_f1.png", dpi=300, bbox_inches="tight")
plt.show()
''')
code('''
fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
for ax, col, ylabel, tag in zip(axes, ["recall_Granite", "granite_to_andesite", "andesite_to_granite"],
        ["Recall Granite", "Laju Granite → Andesite", "Laju Andesite → Granite"], ["(a)", "(b)", "(c)"]):
    for v in VARS:
        m = df[df["variant"] == v].groupby(["seed", "noise"])[col].mean().groupby("noise").agg(["mean", "std"])
        se = m["std"] / np.sqrt(df["seed"].nunique())
        ax.errorbar(m.index, m["mean"], yerr=1.96 * se, marker="o", capsize=3, color=COLORS[v], label=NAMES[v])
    ax.set_xticks(NOISES); ax.set_xlabel("Level noise (%)"); ax.set_ylabel(ylabel)
    ax.set_title(tag, loc="left", fontweight="bold")
axes[0].legend(loc="upper right", fontsize=8)
fig.tight_layout(); fig.savefig(FIG_DIR / "fig29_ablation_noise_granite_andesite.png", dpi=300, bbox_inches="tight")
plt.show()
''')

md('''
## 10. Interpretasi dan Perspektif Reviewer

**Temuan (30 *seed*, rerata enam algoritma; angka rinci di Tabel 35-40 dan naskah Bagian 3.9).**
- N1 didukung: kenaikan F1-macro akibat penghilangan lapisan dalam mengecil dari +0,177 (0%) ke +0,139 (20%) tetapi tetap besar.
- N2 terpenuhi secara formal: recall Granite turun dan laju Granite→Andesite naik pada lapisan terkunci di 5% dan 10%; pelemahan recall pada 20% tidak dapat dibedakan dari nol, sedangkan pelemahan Granite→Andesite nyata.
- N3 didukung: varian terkunci lebih rendah daripada kontrol tiga-lapis acak pada seluruh level *noise* (H3 tetap tidak didukung).
- N4 TIDAK didukung: korelasi Spearman minimum 0,60 (kontrol acak, *noise* 20%).
- Teramati tetapi tidak dihipotesiskan: kontrol acak lebih rendah daripada *baseline* ketika ada *noise* (eksploratori; penyebab belum dijelaskan). Pemburukan SVM akibat *noise* terulang pada keempat generator.

**Perspektif reviewer.**
- *Kekuatan:* hipotesis dan kriteria ditulis dan di-*hash* sebelum data ber-*noise* dibangkitkan; 30 *seed*; unit analisis berpasangan; baseline mereproduksi hasil multi-*seed* secara persis.
- *Kelemahan:* hipotesis ditulis setelah hasil 0% diketahui (terinformasi, bukan buta); hiperparameter dari *baseline* satu *seed* tidak dituning ulang per varian; satu generator; enam algoritma memberi uji peringkat berdaya rendah; kode analisis sempat diuji pada lima *seed* pertama.
- *Kritik yang mungkin:* "efek lapisan dalam mungkin artefak nilai kunci 5.000 Ω·m" (belum divariasikan) dan "kontrol acak membatasi litologi dalam berbeda dari target". Perbaikan: variasikan nilai kunci dan tuning ulang per varian pada penelitian lanjutan.
''')

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "notebooks" / "12_ablation_noise_analysis.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("written", out, len(cells), "cells")
