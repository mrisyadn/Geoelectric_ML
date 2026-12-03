"""Membangun notebooks/11_field_transfer_ilorin.ipynb (sel markdown + kode)."""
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
# Notebook 11 — Uji Transfer Kualitatif ke Data VES Lapangan (Ilorin, Nigeria)

**Penelitian:** Comparative Evaluation of Machine Learning Algorithms for Lithology
Classification Using Synthetic Electrical Resistivity Survey Data

**Tanggung jawab notebook ini (single responsibility):** menguji secara **kualitatif dan tanpa label**
seberapa jauh kurva VES lapangan berada dari distribusi data sintetik, dan seberapa konsisten enam
algoritma memprediksi kelas litologi pada kurva lapangan tersebut.

---

## 1. Dasar Teori dan Batasan Klaim

**Data:** 85 sounding Schlumberger di Ilorin (AB/2 1-100 m; 20 nilai AB/2 unik). Data tidak memiliki
label litologi, jadi **tidak ada akurasi yang dilaporkan** dan notebook ini tidak boleh dibaca sebagai
validasi lapangan. Sumber: Data in Brief (PMC7358263) dan Mendeley Data (mph6p2f2xn); lisensi berkas
perlu diverifikasi sebelum redistribusi.

**Prosedur (label-free):**
1. *Pembersihan:* nama kolom ganda di berkas sumber (VES31, VES58) dipetakan ke VES32 dan VES59 menurut
   berkas koordinat (**asumsi**, harus dikonfirmasi terhadap publikasi). Titik AB/2 yang diukur dua kali
   (pergantian jarak MN) dirata-ratakan.
2. *Perkiraan noise lapangan* dari selisih pembacaan berulang (batas atas kasar: mencakup efek pergantian MN).
3. *Dataset sintetik pada geometri lapangan:* forward modelling DLF langsung pada 20 AB/2 hasil ukur,
   sehingga data lapangan **tidak diinterpolasi**.
4. *Pergeseran domain:* jarak tetangga terdekat (1-NN) dalam ruang log10(rho_a) dari kurva lapangan ke
   data sintetik, dibandingkan dengan jarak sampel sintetik *held-out* pada level noise yang sama.
5. *Prediksi dan konsistensi:* enam algoritma (hiperparameter seed 42 per level noise, tanpa tuning ulang)
   dilatih pada data sintetik lalu memprediksi 85 kurva lapangan; konsistensi diukur dengan kesepakatan
   antar-algoritma (suara mayoritas, proporsi unanimous, kappa Fleiss).

**Catatan status hipotesis:** analisis ini **eksploratori**. Pemeriksaan cepat sebelumnya (pada grid
interpolasi) sudah menunjukkan sebagian besar kurva lapangan jauh dari data sintetik; notebook ini
mengulangnya secara terkontrol dan tidak diklaim sebagai uji hipotesis terdaftar.

### 1.1 Input / Output / Kompleksitas
- **Input:** `data/field/ilorin/*.xlsx`, `data/processed/trained_models_summary.pkl`.
- **Output:** `tables/table31-34*.csv`, `figures/fig24-27*.png`.
- **Kompleksitas:** O(n_lapangan x n_sintetik x n_AB2) untuk 1-NN; pelatihan enam algoritma beberapa menit CPU.

### 1.2 Asumsi dan keterbatasan (penting untuk reviewer)
- Model 1D berlapis horizontal; heterogenitas lateral dan anisotropi tidak dimodelkan.
- Rentang resistivitas sintetik mengikuti Telford (batuan segar); batuan dasar lapuk tropis dapat berada
  di luar rentang tersebut, sehingga label kelas sintetik tidak harus bermakna geologi untuk data lapangan.
- Hiperparameter berasal dari tuning pada grid AB/2 log-spasi 1,5-150 m, bukan pada grid lapangan.
- Kesepakatan antar-algoritma bukan akurasi; algoritma dapat sepakat pada jawaban yang salah.
- Tanpa log bor: klaim dibatasi pada konsistensi dan pergeseran domain.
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
    "src/geoelectric_ml/field_transfer.py",
    "data/field/ilorin/vesdata.xlsx",
    "data/field/ilorin/Appendix_II_coordinates_XY.xlsx",
    "data/processed/trained_models_summary.pkl",
]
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

from geoelectric_ml import field_transfer as ft
from geoelectric_ml import multiseed as ms
from geoelectric_ml.preprocessing import split_and_scale

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 300, "font.family": "serif", "font.size": 11,
    "axes.labelsize": 12, "axes.titlesize": 13, "legend.fontsize": 10,
    "xtick.labelsize": 10, "ytick.labelsize": 10, "axes.grid": True, "grid.alpha": 0.3,
})
ROOT = Path(PROJECT_ROOT)
FIG_DIR, TAB_DIR = ROOT / "figures", ROOT / "tables"
DATA = ROOT / "data" / "field" / "ilorin"
SEED = 42
CLASS_COLORS = {"Clay": "#CC79A7", "Sand": "#E69F00", "Sandstone": "#56B4E9",
                "Andesite": "#009E73", "Granite": "#0072B2"}
print("numpy", np.__version__, "| pandas", pd.__version__, "| scipy", scipy.__version__, "| sklearn", sklearn.__version__)
''')

md('''
## 3. Muat dan Bersihkan Data Lapangan

Pemetaan nama ganda dan estimasi noise dari pembacaan berulang dicetak agar dapat diaudit.
''')
code('''
FIELD = ft.load_ilorin_ves(DATA / "vesdata.xlsx", DATA / "Appendix_II_coordinates_XY.xlsx")
AB2 = FIELD.ab2
print("Stasiun:", len(FIELD.names), "| AB/2 unik:", AB2.astype(int).tolist())
print("Nama kolom ganda yang dikoreksi:", FIELD.renamed)
noise_est = ft.estimate_overlap_noise(FIELD.overlap_log_ratios)
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in noise_est.items()})
print(f"rho_a lapangan: min {FIELD.rho_a.min():.0f}, median {np.median(FIELD.rho_a):.0f}, "
      f"max {FIELD.rho_a.max():.0f} Ohm.m")
print(f"Stasiun dengan rho_a maksimum > 1000 Ohm.m: {(FIELD.rho_a.max(axis=1) > 1000).sum()} dari {len(FIELD.names)}")
''')

md('''
## 4. Dataset Sintetik pada Geometri Lapangan

Seed 42 (seperti eksperimen utama); noise 0, 5, dan 10%. Level 5 dan 10% dipilih karena estimasi noise
lapangan di atas (sekitar 3% robust sampai 8% SD) berada di antara keduanya.
''')
code('''
base = ft.generate_synthetic_on_grid(SEED, AB2)
sets = ms.build_noise_datasets(base, SEED, (5, 10))
feat = [f"AB2_{i + 1}" for i in range(len(AB2))]
print({lvl: d.shape for lvl, d in sets.items()})
print(base["Lithology"].value_counts().to_dict())
''')

md('''
## 5. Kurva Lapangan vs Selubung Sintetik (Gambar 24)

Pita gelap = persentil 25-75, pita terang = persentil 1-99 dari kurva sintetik (noise 10%) pada
AB/2 yang sama. Kurva lapangan di luar pita terang tidak dapat dihasilkan oleh generator pada AB/2 itu.
''')
code('''
syn = sets[10][feat].to_numpy()
p01, p25, p50, p75, p99 = np.percentile(syn, [1, 25, 50, 75, 99], axis=0)
outside = (FIELD.rho_a < p01) | (FIELD.rho_a > p99)
frac_out_by_ab2 = outside.mean(axis=0)
frac_any = outside.any(axis=1).mean()
below = (FIELD.rho_a < p01).mean()
above = (FIELD.rho_a > p99).mean()
print(f"Titik data di luar persentil 1-99 sintetik: {outside.mean():.1%} "
      f"(di bawah {below:.1%}, di atas {above:.1%}); stasiun dengan >=1 titik di luar: {frac_any:.1%}")

fig, ax = plt.subplots(figsize=(7.5, 5.2))
ax.fill_between(AB2, p01, p99, color="#9ecae1", alpha=0.35, label="Sintetik, persentil 1-99")
ax.fill_between(AB2, p25, p75, color="#3182bd", alpha=0.45, label="Sintetik, persentil 25-75")
ax.plot(AB2, p50, color="#08519c", ls="--", lw=1.6, label="Sintetik, median")
for k, row in enumerate(FIELD.rho_a):
    ax.plot(AB2, row, color="0.35", alpha=0.25, lw=0.8, label="Lapangan (85 VES)" if k == 0 else None)
ax.plot(AB2, np.median(FIELD.rho_a, axis=0), color="black", lw=2.2, label="Lapangan, median")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("AB/2 (m)"); ax.set_ylabel("Resistivitas semu (Ω·m)")
ax.set_title("Kurva VES lapangan Ilorin terhadap selubung data sintetik")
ax.legend(loc="upper left")
fig.tight_layout(); fig.savefig(FIG_DIR / "fig24_field_vs_synthetic_envelope.png", dpi=300)
plt.show()
''')

md('''
### 5.1 Bentuk Kurva: Cekungan Konduktif Tipe H (Tabel 31b)

Gambar 24 menunjukkan median lapangan memiliki **cekungan** (turun lalu naik), sedangkan median sintetik
naik monoton. Hal ini dikuantifikasi dengan kriteria tetap: minimum interior pada kurva log yang
dihaluskan rata-rata bergerak 3 titik, dengan nilai minimum paling sedikit 1,5 kali lebih rendah
daripada rho_a awal dan rho_a akhir (lapisan tengah konduktif, tipe H). Kriteria yang sama diterapkan
pada kurva sintetik (noise 10%) per kelas target.
''')
code('''
def h_type_share(curves: np.ndarray, ratio: float = 1.5) -> float:
    """Porsi kurva bertipe H: minimum interior pada kurva log (rerata bergerak 3 titik)."""
    lg = np.log10(curves)
    kernel = np.ones(3) / 3
    smooth = np.array([np.convolve(r, kernel, mode="valid") for r in lg])
    imin = smooth.argmin(axis=1)
    interior = (imin > 0) & (imin < smooth.shape[1] - 1)
    depth_start = lg[:, 0] - smooth.min(axis=1)
    depth_end = lg[:, -1] - smooth.min(axis=1)
    return float(np.mean(interior & (depth_start >= np.log10(ratio)) & (depth_end >= np.log10(ratio))))

rows = [{"kelompok": "Lapangan (85 VES)", "porsi_tipe_H": h_type_share(FIELD.rho_a)}]
lab = sets[10]["Lithology"].to_numpy()
for c in ["Clay", "Sand", "Sandstone", "Andesite", "Granite"]:
    rows.append({"kelompok": f"Sintetik {c} (noise 10%)",
                 "porsi_tipe_H": h_type_share(sets[10].loc[lab == c, feat].to_numpy())})
rows.append({"kelompok": "Sintetik semua kelas (noise 10%)", "porsi_tipe_H": h_type_share(sets[10][feat].to_numpy())})
table31b = pd.DataFrame(rows)
table31b.to_csv(TAB_DIR / "table31b_field_curve_type_share.csv", index=False)
print(table31b.round(3).to_string(index=False))

# sensitivitas terhadap ambang kedalaman cekungan (analisis ketahanan, bukan pilihan ambang)
sens = []
for r in (1.25, 1.5, 2.0, 3.0):
    sens.append({"rasio_ambang": r,
                 "lapangan": h_type_share(FIELD.rho_a, r),
                 "sintetik_semua_kelas_noise10": h_type_share(sets[10][feat].to_numpy(), r),
                 "sintetik_semua_kelas_noise5": h_type_share(sets[5][feat].to_numpy(), r)})
table31c = pd.DataFrame(sens)
table31c.to_csv(TAB_DIR / "table31c_field_curve_type_threshold_sensitivity.csv", index=False)
print(); print(table31c.round(3).to_string(index=False))
''')

md('''
## 6. Pergeseran Domain: Jarak 1-NN (Tabel 31, Gambar 25)

Jarak 1-NN dihitung dalam ruang log10(rho_a) dengan 20 fitur. Pembanding wajar adalah sampel sintetik
*held-out* (500 sampel) pada level noise yang sama, karena sintetik tanpa noise secara sistematis lebih
rapat daripada kurva bernoise.
''')
code('''
F_LOG = np.log10(FIELD.rho_a)
rows, dist_store = [], {}
for lvl in (0, 5, 10):
    X_LOG = np.log10(np.clip(sets[lvl][feat].to_numpy(), 1e-3, None))
    out = ft.nn_distance_summary(X_LOG, F_LOG, n_holdout=500, seed=SEED)
    dist_store[lvl] = out
    rows.append({
        "noise_sintetik_pct": lvl,
        "median_jarak_heldout_sintetik": float(np.median(out["d_synth"])),
        "p95_jarak_heldout_sintetik": out["p95_synth"],
        "median_jarak_lapangan": float(np.median(out["d_field"])),
        "rasio_median": out["ratio_median"],
        "porsi_lapangan_di_atas_p95": out["frac_above_p95"],
    })
table31 = pd.DataFrame(rows)
table31.to_csv(TAB_DIR / "table31_field_domain_shift.csv", index=False)
print(table31.round(3).to_string(index=False))
''')
code('''
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axes[0]
d_h, d_f = dist_store[10]["d_synth"], dist_store[10]["d_field"]
for d, lab, col in [(d_h, "Sintetik held-out (noise 10%)", "#3182bd"), (d_f, "Lapangan (85 VES)", "black")]:
    xs = np.sort(d)
    ax.step(xs, np.arange(1, len(xs) + 1) / len(xs), where="post", color=col, lw=2, label=lab)
ax.axvline(dist_store[10]["p95_synth"], color="#de2d26", ls="--", lw=1.4, label="Persentil 95 sintetik")
ax.set_xlabel("Jarak 1-NN ke data latih sintetik (log10 Ω·m)")
ax.set_ylabel("Fungsi sebaran kumulatif")
ax.set_title("(a) Sebaran jarak 1-NN, noise 10%")
ax.legend(loc="lower right")
ax = axes[1]
lv = table31["noise_sintetik_pct"].astype(str) + "%"
ax.bar(lv, table31["porsi_lapangan_di_atas_p95"] * 100, color="#756bb1", width=0.55)
ax.axhline(5, color="#de2d26", ls="--", lw=1.4, label="Harapan bila lapangan ~ sintetik (5%)")
ax.set_ylim(0, 125)
ax.set_yticks(range(0, 101, 20))
ax.set_xlabel("Level noise sintetik pembanding")
ax.set_ylabel("Kurva lapangan di atas persentil 95 (%)")
ax.set_title("(b) Porsi kurva lapangan di luar sebaran")
ax.legend(loc="upper right")
fig.tight_layout(); fig.savefig(FIG_DIR / "fig25_field_domain_shift.png", dpi=300)
plt.show()
''')

md('''
## 7. Prediksi Enam Algoritma pada Kurva Lapangan (Tabel 32-34, Gambar 26-27)

Pelatihan pada data sintetik bergeometri lapangan (split 80/20, seed 42, StandardScaler dari data latih).
Dua level noise latih (5% dan 10%) dilaporkan sebagai analisis sensitivitas. Akurasi uji sintetik
dilaporkan hanya untuk memastikan pipeline berfungsi pada geometri baru; **bukan** kinerja lapangan.
''')
code('''
best = ms.load_best_params(ROOT / "data" / "processed" / "trained_models_summary.pkl")
ALGOS = list(ms.ALGORITHMS)
results = {}
for lvl in (5, 10):
    prep = split_and_scale(sets[lvl], label_column="Lithology", test_size=ms.TEST_SIZE, random_state=SEED)
    classes = list(prep.class_names)
    Xf = prep.scaler.transform(FIELD.rho_a)  # scaler di-fit pada ndarray (tanpa nama fitur)
    field_pred, test_pred, test_acc = {}, {}, {}
    y_test = np.asarray(prep.y_test)
    for algo in ALGOS:
        est = ms.make_estimator(algo, best[(f"noise{lvl}", algo)], SEED)
        est.fit(prep.X_train_scaled, prep.y_train)
        field_pred[algo] = np.array(classes)[np.asarray(est.predict(Xf)).ravel().astype(int)]
        tp = np.asarray(est.predict(prep.X_test_scaled)).ravel().astype(int)
        test_pred[algo] = np.array(classes)[tp]
        test_acc[algo] = float((tp == y_test).mean())
    results[lvl] = {"classes": classes, "field": field_pred, "test": test_pred, "acc": test_acc,
                    "y_test": np.array(classes)[y_test]}
    print(f"noise latih {lvl}%: akurasi uji sintetik per algoritma:",
          {a: round(v, 3) for a, v in test_acc.items()})
''')
code('''
summary_rows, dist_rows, agree_frames = [], [], {}
for lvl, res in results.items():
    classes = res["classes"]
    L_field = np.stack([res["field"][a] for a in ALGOS], axis=1)
    L_test = np.stack([res["test"][a] for a in ALGOS], axis=1)
    win_f, nv_f = ft.majority_vote(L_field, classes)
    win_t, nv_t = ft.majority_vote(L_test, classes)
    res["winner"], res["n_votes"] = win_f, nv_f
    summary_rows.append({
        "noise_latih_pct": lvl,
        "unanimous_lapangan": float(np.mean(nv_f == len(ALGOS))),
        "unanimous_uji_sintetik": float(np.mean(nv_t == len(ALGOS))),
        "kappa_fleiss_lapangan": ft.fleiss_kappa(L_field, classes),
        "kappa_fleiss_uji_sintetik": ft.fleiss_kappa(L_test, classes),
        "akurasi_suara_mayoritas_uji_sintetik": float(np.mean(win_t == res["y_test"])),
    })
    for algo in ALGOS + ["Suara mayoritas"]:
        lab = win_f if algo == "Suara mayoritas" else res["field"][algo]
        vc = pd.Series(lab).value_counts()
        dist_rows.append({"noise_latih_pct": lvl, "algoritma": algo, **{c: int(vc.get(c, 0)) for c in classes}})
    agree = pd.DataFrame(
        [[float(np.mean(res["field"][a] == res["field"][b])) for b in ALGOS] for a in ALGOS],
        index=ALGOS, columns=ALGOS)
    agree_frames[lvl] = agree
table32 = pd.DataFrame(summary_rows)
table33 = pd.DataFrame(dist_rows)
table34 = pd.concat({f"noise_latih_{k}": v for k, v in agree_frames.items()}, names=["skenario", "algoritma"])
table32.to_csv(TAB_DIR / "table32_field_consistency_summary.csv", index=False)
table33.to_csv(TAB_DIR / "table33_field_prediction_distribution.csv", index=False)
table34.to_csv(TAB_DIR / "table34_field_pairwise_agreement.csv")
print(table32.round(3).to_string(index=False)); print(); print(table33.to_string(index=False))
st = results[10]
station = pd.DataFrame({"stasiun": FIELD.names, "easting_min": FIELD.easting, "northing_min": FIELD.northing,
                        **{f"pred_{a}": st["field"][a] for a in ALGOS},
                        "mayoritas_noise10": st["winner"], "suara_mayoritas": st["n_votes"],
                        "mayoritas_noise5": results[5]["winner"], "suara_mayoritas_noise5": results[5]["n_votes"]})
station.to_csv(ROOT / "data" / "field" / "ilorin_predictions_per_station.csv", index=False)
print("\\nKelas mayoritas (noise latih 10%) vs 5%: sama pada",
      f"{(station.mayoritas_noise10 == station.mayoritas_noise5).mean():.1%} stasiun")
''')
code('''
res = results[10]
classes = ["Clay", "Sand", "Sandstone", "Andesite", "Granite"]
labels = ALGOS + ["Suara mayoritas"]
counts = pd.DataFrame(
    {c: [int((res["field"][a] == c).sum()) for a in ALGOS] + [int((res["winner"] == c).sum())] for c in classes},
    index=labels)
DISPLAY = {"DecisionTree": "Decision Tree", "RandomForest": "Random Forest"}
ypos = np.arange(len(labels))
fig, ax = plt.subplots(figsize=(8.2, 4.6))
left = np.zeros(len(labels))
for c in classes:
    ax.barh(ypos, counts[c].to_numpy(), left=left, color=CLASS_COLORS[c], label=c, edgecolor="white")
    left += counts[c].to_numpy()
ax.set_yticks(ypos)
ax.set_yticklabels([DISPLAY.get(a, a) for a in labels])
ax.invert_yaxis()
ax.set_xlabel("Jumlah stasiun VES (dari 85)")
ax.set_ylabel("Algoritma")
ax.set_title("Kelas litologi sintetik terdekat per algoritma (noise latih 10%)")
ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.16))
ax.grid(axis="y", alpha=0)
fig.tight_layout(); fig.savefig(FIG_DIR / "fig26_field_predicted_class_distribution.png", dpi=300)
plt.show()
''')
code('''
fig, ax = plt.subplots(figsize=(7.4, 6.0))
for c in classes:
    m = (res["winner"] == c)
    sizes = 25 + 22 * (res["n_votes"][m] - 1)
    ax.scatter(FIELD.easting[m], FIELD.northing[m], s=sizes, color=CLASS_COLORS[c], edgecolor="black",
               linewidth=0.5, alpha=0.9, label=f"{c} (n={m.sum()})")
ax.set_xlabel("Easting (min, sesuai berkas sumber)")
ax.set_ylabel("Northing (min, sesuai berkas sumber)")
ax.set_title("Sebaran kelas mayoritas per stasiun VES\\n(ukuran titik = jumlah algoritma yang sepakat)")
ax.legend(title="Kelas mayoritas", loc="best")
ax.set_aspect("equal", adjustable="datalim")
fig.tight_layout(); fig.savefig(FIG_DIR / "fig27_field_prediction_map.png", dpi=300)
plt.show()
''')

md('''
## 8. Interpretasi, Kelemahan, dan Perspektif Reviewer

Ringkasan angka dicetak oleh sel di bawah langsung dari tabel, sehingga teks naskah dapat disalin tanpa
pengetikan manual.
''')
code('''
t = table31.set_index("noise_sintetik_pct")
print(f"Pergeseran domain (pembanding noise 10%): {t.loc[10, 'porsi_lapangan_di_atas_p95']:.1%} kurva lapangan "
      f"di atas persentil 95 jarak 1-NN sintetik (harapan 5%); rasio median {t.loc[10, 'rasio_median']:.1f}x.")
print(f"Titik data di luar persentil 1-99 selubung sintetik: {outside.mean():.1%}; "
      f"di bawah {below:.1%}, di atas {above:.1%}.")
s = table32.set_index("noise_latih_pct")
for lvl in (5, 10):
    print(f"Noise latih {lvl}%: unanimous lapangan {s.loc[lvl, 'unanimous_lapangan']:.1%} vs "
          f"uji sintetik {s.loc[lvl, 'unanimous_uji_sintetik']:.1%}; kappa Fleiss "
          f"{s.loc[lvl, 'kappa_fleiss_lapangan']:.2f} vs {s.loc[lvl, 'kappa_fleiss_uji_sintetik']:.2f}.")
print("Distribusi mayoritas (noise 10%):", pd.Series(results[10]["winner"]).value_counts().to_dict())
''')
md('''
**Perspektif reviewer**

| Aspek | Penilaian |
|---|---|
| Kelebihan | Data lapangan terbuka; kurva tidak diinterpolasi karena sintetik dibangkitkan pada AB/2 yang sama; pembanding noise yang setara; semua angka dari tabel. |
| Kelemahan | Tanpa label, tidak ada akurasi; kelas sintetik (Telford, batuan segar) belum tentu bermakna untuk batuan dasar lapuk; hiperparameter tidak disetel pada geometri lapangan; nama kolom ganda diasumsikan. |
| Kritik yang mungkin | "Prediksi pada data di luar distribusi tidak bermakna." / "Kesepakatan algoritma bukan bukti." / "Mengapa hanya Ilorin?" |
| Perbaikan | Posisikan sebagai uji pergeseran domain (sim-to-real gap), bukan validasi; tambahkan data VES berlabel bor (mis. log hidrogeologi) untuk klaim akurasi; sesuaikan rentang resistivitas dengan geologi lokal pada penelitian lanjutan. |
''')

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
out = ROOT / "notebooks" / "11_field_transfer_ilorin.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("ditulis:", out, "|", len(cells), "sel")
