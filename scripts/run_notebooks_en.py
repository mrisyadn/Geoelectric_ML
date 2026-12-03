"""Menjalankan notebook (sel kode saja) di salinan kerja dan menghasilkan figures/en/.

Pemakaian (dari salinan proyek, bukan repo utama):
    python scripts/run_notebooks_en.py 01_generate_model 05_machine_learning ...

Sel yang berisi git push / pip / magic dilewati. Matplotlib memakai backend Agg.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from geoelectric_ml import figure_i18n as fi  # noqa: E402

SKIP_MARKERS = ("git push", "git add", "git commit", "OPSIONAL")

# Notebook yang melatih ulang model (mahal / tidak identik) hanya dijalankan sel setup + sel gambar;
# data masukan gambar dibaca dari tabel keluaran yang sudah ada.
PRESETS: dict[str, dict] = {
    # trained_models_all.pkl hasil rekonstruksi hanya memuat 4 level noise (tanpa combined_noise).
    "06_evaluation": {
        "replace": [('dataset_names = ["noise0", "noise5", "noise10", "noise20", "combined_noise"]',
                     'dataset_names = ["noise0", "noise5", "noise10", "noise20"]'),
                    # fig12 memuat 30 kombinasi (termasuk combined_noise): baca dari tabel utama.
                    ("df_comparison = pd.DataFrame(comparison_rows)",
                     "df_comparison = pd.read_csv(Path(PROJECT_ROOT) / 'tables' / 'table10_cv_vs_test_comparison.csv')")],
    },
    "05_machine_learning": {
        "cells": {2, 3, 15},
        "prelude_before": 15,
        "prelude": "from pathlib import Path; df_training_summary = pd.read_csv(Path(PROJECT_ROOT) / 'tables' / 'table06_training_summary.csv')",
    },
}


def run_notebook(name: str) -> None:
    """Eksekusi semua sel kode notebook ``name`` dalam satu namespace."""
    nb = json.loads((ROOT / "notebooks" / f"{name}.ipynb").read_text(encoding="utf-8"))
    ns: dict = {"__name__": "__main__", "display": lambda *a: print(*a)}
    os.chdir(ROOT / "notebooks")
    preset = PRESETS.get(name)
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        if preset and "cells" in preset and i not in preset["cells"]:
            continue
        if preset and i == preset.get("prelude_before"):
            exec(preset["prelude"], ns)
        src = "".join(cell["source"])
        for old, new in (preset or {}).get("replace", []):
            src = src.replace(old, new)
        if any(m in src for m in SKIP_MARKERS):
            print(f"[{name}] skip cell {i}")
            continue
        src = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith(("!", "%")))
        exec(compile(src, f"{name}[{i}]", "exec"), ns)
        print(f"[{name}] cell {i} ok", flush=True)


if __name__ == "__main__":
    fi.install_savefig_hook()
    for nm in sys.argv[1:]:
        run_notebook(nm)
    fig_en = ROOT / "figures" / "en"
    fig_en.mkdir(exist_ok=True)
    fi.dump_inventory(fig_en / ("_inventory_" + "+".join(a[:2] for a in sys.argv[1:]) + ".json"))
    rep = fi.untranslated_report()
    print("Gambar dengan string belum diterjemahkan:", {k: len(v) for k, v in rep.items()})
