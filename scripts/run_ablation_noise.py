"""Ablasi ketahanan terhadap noise (5, 10, 20%) untuk daftar seed (checkpoint per seed).

Keluaran ke ``data/ablation_noise/`` (terpisah dari ablasi noise 0% di ``data/ablation/``).
Contoh:  PYTHONPATH=src python scripts/run_ablation_noise.py 1001 1002 ...
"""
import logging
import sys
from pathlib import Path

from geoelectric_ml import ablation as ab
from geoelectric_ml import multiseed as ms

ROOT = Path(__file__).resolve().parents[1]
NOISE_LEVELS = (5, 10, 20)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    seeds = [int(s) for s in sys.argv[1:]]
    best = ms.load_best_params(ROOT / "data" / "processed" / "trained_models_summary.pkl")
    for s in seeds:
        ab.run_ablation_seed_with_checkpoint(
            s, best, ROOT / "data" / "ablation_noise", noise_levels=NOISE_LEVELS
        )
        print(f"seed {s} done", flush=True)
