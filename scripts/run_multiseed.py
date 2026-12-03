"""Menjalankan eksperimen multi-seed secara bertahap dengan checkpoint per seed.

Penggunaan:  python scripts/run_multiseed.py 42 1001 1002 ...
"""
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from geoelectric_ml import multiseed as ms  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")

if __name__ == "__main__":
    best = ms.load_best_params(ROOT / "data" / "processed" / "trained_models_summary.pkl")
    for s in map(int, sys.argv[1:]):
        ms.run_seed_with_checkpoint(s, best, ROOT / "data" / "multiseed")
