"""
multiseed_stats.py
==================

Analisis statistik hasil eksperimen multi-seed (Notebook 8).

Dasar teori
-----------
Perbandingan beberapa algoritma pada beberapa "blok" (di sini: seed, yang
mewakili dataset/split/inisialisasi independen) mengikuti protokol
Demsar (2006, *JMLR* 7, 1-30):

1. Uji omnibus Friedman (non-parametrik, blok = seed) untuk H0: seluruh
   algoritma setara.
2. Jika H0 ditolak, uji post-hoc. Di sini dipakai (a) jarak kritis Nemenyi
   (CD) untuk visualisasi rata-rata peringkat, dan (b) uji Wilcoxon
   signed-rank berpasangan dengan koreksi Holm (Holm, 1979) untuk
   perbandingan tiap pasangan.
3. Interval kepercayaan 95% rata-rata lintas seed dihitung dengan distribusi
   t (n kecil), dan selisih berpasangan dengan bootstrap persentil.

Asumsi dan keterbatasan
-----------------------
- Seed dianggap blok independen. Namun semua seed berbagi hyperparameter
  tetap dari seed 42 (lihat `multiseed.py`).
- Dengan n seed = 30, daya uji Wilcoxon memadai untuk selisih >= ~0,3 SD;
  selisih yang lebih kecil tidak akan terdeteksi.
- Uji dilakukan terpisah per tingkat noise; p-value tidak dikoreksi lintas
  tingkat noise kecuali disebutkan (Holm diterapkan hanya antar-pasangan
  algoritma dalam satu tingkat noise).

Kompleksitas
------------
O(k^2 * n) untuk k algoritma dan n seed.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats


def mean_ci_table(
    df: pd.DataFrame, metric: str = "f1_macro", confidence: float = 0.95
) -> pd.DataFrame:
    """Rata-rata, SD, dan CI-t lintas seed per (noise, algoritma).

    Returns
    -------
    pd.DataFrame
        Kolom: noise, algorithm, n, mean, sd, ci_low, ci_high.
    """
    rows = []
    for (noise, algo), g in df.groupby(["noise", "algorithm"]):
        x = g[metric].to_numpy(dtype=float)
        n = len(x)
        m = x.mean()
        sd = x.std(ddof=1) if n > 1 else float("nan")
        half = stats.t.ppf(0.5 + confidence / 2, n - 1) * sd / np.sqrt(n) if n > 1 else float("nan")
        rows.append(
            {"noise": noise, "algorithm": algo, "n": n, "mean": m, "sd": sd,
             "ci_low": m - half, "ci_high": m + half}
        )
    return pd.DataFrame(rows)


def per_seed_overall(df: pd.DataFrame, metric: str = "f1_macro") -> pd.DataFrame:
    """Rata-rata metrik lintas level noise per (seed, algoritma) -> matriks seed x algoritma."""
    return df.groupby(["seed", "algorithm"])[metric].mean().unstack("algorithm")


def friedman_with_ranks(matrix: pd.DataFrame) -> dict:
    """Uji Friedman + rata-rata peringkat untuk matriks blok x algoritma.

    Peringkat 1 = nilai tertinggi (metrik makin besar makin baik).

    Returns
    -------
    dict
        statistic, p_value, avg_ranks (Series), n_blocks, k.
    """
    clean = matrix.dropna()
    stat, p = stats.friedmanchisquare(*[clean[c].to_numpy() for c in clean.columns])
    ranks = clean.rank(axis=1, ascending=False, method="average")
    return {
        "statistic": float(stat),
        "p_value": float(p),
        "avg_ranks": ranks.mean().sort_values(),
        "n_blocks": len(clean),
        "k": clean.shape[1],
    }


def nemenyi_critical_difference(k: int, n: int, alpha: float = 0.05) -> float:
    """Jarak kritis Nemenyi: CD = q_alpha / sqrt(2) * sqrt(k(k+1)/(6n))."""
    q = stats.studentized_range.ppf(1 - alpha, k, np.inf) / np.sqrt(2)
    return float(q * np.sqrt(k * (k + 1) / (6.0 * n)))


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    """Koreksi Holm-Bonferroni (step-down); mengembalikan p ter-adjust (monoton)."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def pairwise_wilcoxon_holm(matrix: pd.DataFrame) -> pd.DataFrame:
    """Wilcoxon signed-rank berpasangan antar algoritma dengan koreksi Holm.

    Returns
    -------
    pd.DataFrame
        Kolom: algo_a, algo_b, mean_diff (a-b), p_raw, p_holm, significant.
    """
    clean = matrix.dropna()
    rows = []
    for a, b in combinations(clean.columns, 2):
        d = clean[a].to_numpy() - clean[b].to_numpy()
        if np.allclose(d, 0):
            p = 1.0
        else:
            p = float(stats.wilcoxon(clean[a], clean[b], zero_method="wilcox").pvalue)
        rows.append({"algo_a": a, "algo_b": b, "mean_diff": float(d.mean()), "p_raw": p})
    out = pd.DataFrame(rows)
    out["p_holm"] = holm_adjust(out["p_raw"].to_numpy())
    out["significant"] = out["p_holm"] < 0.05
    return out


def bootstrap_paired_diff(
    a: np.ndarray, b: np.ndarray, n_boot: int = 10_000, seed: int = 0, confidence: float = 0.95
) -> tuple[float, float, float]:
    """Bootstrap persentil untuk rata-rata selisih berpasangan (a - b).

    Returns
    -------
    (mean_diff, ci_low, ci_high)
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * (1 - confidence) / 2, 100 * (1 + confidence) / 2])
    return float(d.mean()), float(lo), float(hi)


def win_frequency(matrix: pd.DataFrame) -> pd.Series:
    """Proporsi seed di mana tiap algoritma memiliki nilai tertinggi (ties dibagi rata)."""
    clean = matrix.dropna()
    is_max = clean.eq(clean.max(axis=1), axis=0).astype(float)
    is_max = is_max.div(is_max.sum(axis=1), axis=0)
    return is_max.mean().sort_values(ascending=False)


def stepwise_monotonicity(df: pd.DataFrame, metric: str = "f1_macro") -> pd.DataFrame:
    """Proporsi seed di mana metrik turun pada tiap langkah noise (0->5, 5->10, 10->20).

    Menguji klaim "penurunan monoton": nilai < 1,0 menunjukkan langkah yang
    tidak selalu menurun akibat variabilitas acak.
    """
    steps = [(0, 5), (5, 10), (10, 20)]
    rows = []
    for algo, g in df.groupby("algorithm"):
        piv = g.pivot(index="seed", columns="noise", values=metric)
        rec = {"algorithm": algo}
        for a, b in steps:
            rec[f"drop_{a}to{b}"] = float((piv[b] < piv[a]).mean())
            rec[f"mean_change_{a}to{b}"] = float((piv[b] - piv[a]).mean())
        rec["fully_monotone"] = float(((piv[5] < piv[0]) & (piv[10] < piv[5]) & (piv[20] < piv[10])).mean())
        rows.append(rec)
    return pd.DataFrame(rows)
