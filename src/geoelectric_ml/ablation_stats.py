"""
ablation_stats.py
=================

Analisis statistik hasil eksperimen ablasi multi-seed (Notebook 10).

Dasar teori
-----------
Ablasi menguji hipotesis kausal terbatas: jika kesalahan dominan
"Andesite -> Granite" disebabkan oleh lapisan dalam acak pada generator
(variabel pengganggu), maka menghilangkan atau mengunci lapisan dalam harus
menurunkan laju kesalahan tersebut dan menaikkan F1-macro. Karena variannya
dibangkitkan dengan seed yang sama per variasi, perbandingan antar-variasi
dilakukan *berpasangan per seed* (blok = seed) memakai uji Wilcoxon
signed-rank dan bootstrap persentil, dengan koreksi Holm antar-algoritma.

Asumsi dan keterbatasan
-----------------------
- Variasi memiliki *dimensi masalah berbeda* (jumlah lapisan, ruang
  hipotesis); F1 antar-variasi menunjukkan kesulitan relatif, bukan
  keunggulan model.
- Hyperparameter dipakai dari tuning pada dataset baseline (konservatif).
- Fungsi per level noise (``pooled_contrast_by_noise``, ``did_across_noise``) bekerja pada
  tabel yang memuat kolom ``noise``; ekstrapolasi di luar level yang dijalankan tidak dibenarkan.

Kompleksitas
------------
O(V * A * n) untuk V variasi, A algoritma, n seed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from geoelectric_ml.multiseed_stats import bootstrap_paired_diff, holm_adjust


def summarize_by_variant(
    df: pd.DataFrame, metric: str, confidence: float = 0.95
) -> pd.DataFrame:
    """Rata-rata, SD, dan CI-t lintas seed per (variant, algorithm).

    Returns
    -------
    pd.DataFrame
        Kolom: variant, algorithm, n, mean, sd, ci_low, ci_high.
    """
    rows = []
    for (variant, algo), g in df.groupby(["variant", "algorithm"], sort=False):
        x = g[metric].to_numpy(dtype=float)
        n = len(x)
        sd = x.std(ddof=1) if n > 1 else float("nan")
        half = stats.t.ppf(0.5 + confidence / 2, n - 1) * sd / np.sqrt(n) if n > 1 else float("nan")
        rows.append({"variant": variant, "algorithm": algo, "n": n, "mean": x.mean(),
                     "sd": sd, "ci_low": x.mean() - half, "ci_high": x.mean() + half})
    return pd.DataFrame(rows)


def paired_vs_baseline(
    df: pd.DataFrame, metric: str, baseline: str = "baseline", n_boot: int = 10_000
) -> pd.DataFrame:
    """Selisih berpasangan per seed (variant - baseline) per algoritma.

    Parameters
    ----------
    df : pd.DataFrame
        Tabel hasil ablasi (kolom seed, variant, algorithm, metric).
    metric : str
        Nama kolom metrik.
    baseline : str
        Nama variasi pembanding.
    n_boot : int
        Jumlah resampel bootstrap.

    Returns
    -------
    pd.DataFrame
        Kolom: variant, algorithm, n, mean_diff, ci_low, ci_high, p_wilcoxon,
        p_holm (Holm antar-algoritma dalam satu variasi), wins (jumlah seed
        dengan selisih > 0).
    """
    wide = df.pivot_table(index=["seed", "algorithm"], columns="variant", values=metric)
    out = []
    for variant in [v for v in wide.columns if v != baseline]:
        part = []
        for algo, g in wide.groupby(level="algorithm"):
            g = g.dropna(subset=[variant, baseline])
            a, b = g[variant].to_numpy(), g[baseline].to_numpy()
            md, lo, hi = bootstrap_paired_diff(a, b, n_boot=n_boot, seed=0)
            d = a - b
            p = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
            part.append({"variant": variant, "algorithm": algo, "n": len(d), "mean_diff": md,
                         "ci_low": lo, "ci_high": hi, "p_wilcoxon": p, "wins": int((d > 0).sum())})
        p_adj = holm_adjust(np.array([r["p_wilcoxon"] for r in part]))
        for r, pa in zip(part, p_adj):
            r["p_holm"] = float(pa)
        out.extend(part)
    return pd.DataFrame(out)


def mean_recall_table(df: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    """Recall per kelas, dirata-rata lintas seed dan algoritma, per variasi."""
    cols = [f"recall_{c}" for c in classes]
    return df.groupby("variant", sort=False)[cols].mean().rename(columns=lambda c: c[7:])


def rank_stability(df: pd.DataFrame, metric: str = "f1_macro") -> pd.DataFrame:
    """Rata-rata peringkat algoritma (1 = terbaik) per variasi, blok = seed.

    Returns
    -------
    pd.DataFrame
        Index: algorithm; kolom: variasi; nilai: rata-rata peringkat.
    """
    ranks = {}
    for variant, g in df.groupby("variant", sort=False):
        w = g.pivot(index="seed", columns="algorithm", values=metric).dropna()
        ranks[variant] = w.rank(axis=1, ascending=False).mean()
    return pd.DataFrame(ranks)


def pool_algorithms(df: pd.DataFrame, metrics: list[str], label: str = "Mean of algorithms") -> pd.DataFrame:
    """Rata-rata lintas algoritma per (seed, variant) sebagai satu unit analisis.

    Dipakai untuk menguji efek variasi generator pada tingkat keseluruhan tanpa
    memperlakukan 6 algoritma (yang berbagi data dan split) sebagai replikasi independen.

    Returns
    -------
    pd.DataFrame
        Kolom: seed, variant, algorithm (= ``label``), dan ``metrics``.
    """
    pooled = df.groupby(["seed", "variant"], sort=False)[metrics].mean().reset_index()
    pooled["algorithm"] = label
    return pooled


def pooled_contrast_by_noise(
    df: pd.DataFrame,
    metrics: list[str],
    contrasts: list[tuple[str, str]],
    n_boot: int = 10_000,
) -> pd.DataFrame:
    """Kontras berpasangan per seed pada rerata 6 algoritma, per level noise.

    Parameters
    ----------
    df : pd.DataFrame
        Kolom seed, variant, noise, algorithm, dan ``metrics``.
    metrics : list[str]
    contrasts : list[tuple[str, str]]
        Pasangan (variant, reference); selisih = variant - reference.
    n_boot : int

    Returns
    -------
    pd.DataFrame
        Kolom: noise, metric, variant, reference, n, mean_diff, ci_low, ci_high,
        p_wilcoxon, wins (jumlah seed dengan selisih > 0).
    """
    rows = []
    for lvl, g in df.groupby("noise"):
        pooled = g.groupby(["seed", "variant"])[metrics].mean().reset_index()
        for metric in metrics:
            wide = pooled.pivot(index="seed", columns="variant", values=metric)
            for variant, ref in contrasts:
                a, b = wide[variant].to_numpy(), wide[ref].to_numpy()
                md, lo, hi = bootstrap_paired_diff(a, b, n_boot=n_boot, seed=0)
                d = a - b
                p = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
                rows.append({"noise": int(lvl), "metric": metric, "variant": variant,
                             "reference": ref, "n": len(d), "mean_diff": md, "ci_low": lo,
                             "ci_high": hi, "p_wilcoxon": p, "wins": int((d > 0).sum())})
    return pd.DataFrame(rows)


def did_across_noise(
    df: pd.DataFrame,
    metric: str,
    variant: str,
    reference: str,
    noise_a: int,
    noise_b: int,
    n_boot: int = 10_000,
) -> dict[str, float]:
    """Selisih-dari-selisih: efek(variant - reference) pada noise_a dikurangi pada noise_b.

    Efek dihitung per seed pada rerata 6 algoritma; ``did`` < 0 berarti efek mengecil dari
    noise_b ke noise_a bila efek positif (dan sebaliknya). Digunakan untuk uji atenuasi.

    Returns
    -------
    dict
        effect_a, effect_b, did, ci_low, ci_high, p_wilcoxon.
    """
    eff = {}
    for lvl in (noise_a, noise_b):
        g = df[df["noise"] == lvl].groupby(["seed", "variant"])[metric].mean().unstack("variant")
        eff[lvl] = (g[variant] - g[reference]).sort_index().to_numpy()
    md, lo, hi = bootstrap_paired_diff(eff[noise_a], eff[noise_b], n_boot=n_boot, seed=0)
    d = eff[noise_a] - eff[noise_b]
    p = float(stats.wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    return {"effect_a": float(eff[noise_a].mean()), "effect_b": float(eff[noise_b].mean()),
            "did": md, "ci_low": lo, "ci_high": hi, "p_wilcoxon": p}
