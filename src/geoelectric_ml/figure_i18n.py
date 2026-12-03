"""
figure_i18n.py
==============

Pembuatan varian bahasa Inggris dari seluruh gambar tanpa menyalin kode plotting.

Dasar teori / desain
--------------------
Notebook menghasilkan gambar berlabel Bahasa Indonesia (naskah Indonesia).
Untuk naskah Inggris, setiap pemanggilan ``Figure.savefig`` ke folder
``figures/`` diperluas dengan hook: seluruh artist teks (judul, label sumbu,
legenda, anotasi, label tick kategorikal) diterjemahkan memakai kamus eksak
``i18n_figures_en.json`` lalu disimpan ke ``figures/en/<nama>.png`` dan teks
dikembalikan ke semula. Dengan demikian data, tata letak, dan gaya identik di
kedua bahasa; hanya string yang berbeda.

Input : kamus JSON {teks_ID: teks_EN}; env ``GEO_FIG_LANG_DIR`` (default ``en``).
Output: ``figures/en/*.png`` (300 dpi) dan ``figures/en/_inventory.json``
        (semua string unik per gambar, untuk audit kamus).
Kompleksitas: O(jumlah artist teks) per gambar.

Keterbatasan
------------
- Terjemahan eksak: string baru yang belum ada di kamus dilaporkan oleh
  ``untranslated_report`` agar tidak ada label Indonesia yang lolos.
- Label tick yang dibangkitkan formatter numerik tidak diubah (angka netral).
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Callable

import matplotlib.figure as mfig
import matplotlib.text as mtext
from matplotlib.ticker import FixedFormatter, FuncFormatter

logger = logging.getLogger(__name__)

DICT_PATH = Path(__file__).with_name("i18n_figures_en.json")
_NUMERIC = re.compile(r"^[\s\d.,+\-−−eE%×^$\\{}_()=<>/]*$")
_MATHDEFAULT = re.compile(r"^\$\\mathdefault\{.*\}\$$")

INVENTORY: dict[str, set[str]] = {}
_ORIGINAL_SAVEFIG: Callable | None = None


def load_dictionary(path: Path = DICT_PATH) -> dict[str, str]:
    """Muat kamus terjemahan eksak ID -> EN (kosong bila berkas belum ada)."""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def is_translatable(text: str) -> bool:
    """True bila string bukan murni numerik/simbol/kosong."""
    return bool(text.strip()) and not _NUMERIC.match(text) and not _MATHDEFAULT.match(text)


# Aturan regex untuk label dinamis (dibangkitkan dari data, tidak mungkin dienumerasi di kamus).
PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^noise(\d+)\n\((.+)\)$"), r"Noise \1%\n(\2)"),
    (re.compile(r"^noise(\d+) \((.+)\)$"), r"Noise \1% (\2)"),
    (re.compile(r"^noise(\d+)$"), r"Noise \1%"),
    (re.compile(r"^combined_noise$"), "Combined noise"),
)


def translate_text(text: str, mapping: dict[str, str]) -> str:
    """Terjemahkan satu string (eksak, aturan regex, lalu per-baris untuk multibaris)."""
    if text in mapping:
        return mapping[text]
    for pat, repl in PATTERNS:
        if pat.match(text):
            return pat.sub(repl, text)
    if "\n" in text:
        return "\n".join(mapping.get(line, line) for line in text.split("\n"))
    return text


def translate_figure(fig: mfig.Figure, mapping: dict[str, str]) -> Callable[[], None]:
    """Terjemahkan semua teks pada ``fig`` di tempat; kembalikan fungsi pemulih."""
    fig.canvas.draw()
    saved_text: list[tuple[mtext.Text, str]] = []
    for t in fig.findobj(mtext.Text):
        s = t.get_text()
        if not is_translatable(s):
            continue
        new = translate_text(s, mapping)
        if new != s:
            saved_text.append((t, s))
            t.set_text(new)
    saved_ticks: list[tuple] = []
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            fmt = axis.get_major_formatter()
            if isinstance(fmt, FixedFormatter):
                old = list(fmt.seq)
                fmt.seq = [translate_text(s, mapping) for s in old]
                saved_ticks.append((axis, fmt, old))
            elif isinstance(fmt, FuncFormatter):
                # set_ticklabels(...) pada matplotlib modern memakai FuncFormatter berisi label statis.
                saved_ticks.append((axis, fmt, None))
                axis.set_major_formatter(FuncFormatter(
                    lambda x, pos, f=fmt: translate_text(str(f(x, pos)), mapping)))

    def restore() -> None:
        for t, s in saved_text:
            t.set_text(s)
        for axis, fmt, old in saved_ticks:
            if old is None:
                axis.set_major_formatter(fmt)
            else:
                fmt.seq = old

    return restore


def _record(name: str, fig: mfig.Figure) -> None:
    fig.canvas.draw()
    strings = {t.get_text() for t in fig.findobj(mtext.Text) if is_translatable(t.get_text())}
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            fmt = axis.get_major_formatter()
            if isinstance(fmt, FixedFormatter):
                strings.update(s for s in fmt.seq if is_translatable(s))
    INVENTORY.setdefault(name, set()).update(strings)


def install_savefig_hook(lang_dir: str = "en", mapping: dict[str, str] | None = None) -> None:
    """Pasang hook ``Figure.savefig``: simpan juga varian terjemahan untuk ``figures/*``."""
    global _ORIGINAL_SAVEFIG
    if _ORIGINAL_SAVEFIG is not None:
        return
    mp = load_dictionary() if mapping is None else mapping
    _ORIGINAL_SAVEFIG = mfig.Figure.savefig
    original = _ORIGINAL_SAVEFIG

    def hooked(self: mfig.Figure, fname, *args, **kwargs):
        result = original(self, fname, *args, **kwargs)
        try:
            p = Path(fname)
        except TypeError:
            return result
        if p.parent.name == "figures" and p.suffix.lower() == ".png":
            out_dir = p.parent / lang_dir
            out_dir.mkdir(exist_ok=True)
            _record(p.name, self)
            restore = translate_figure(self, mp)
            try:
                original(self, out_dir / p.name, *args, **kwargs)
            finally:
                restore()
        return result

    mfig.Figure.savefig = hooked  # type: ignore[assignment]


def untranslated_report(mapping: dict[str, str] | None = None) -> dict[str, list[str]]:
    """String pada INVENTORY yang tidak punya entri kamus, per gambar."""
    mp = load_dictionary() if mapping is None else mapping
    return {n: sorted(s for s in strs if s not in mp) for n, strs in INVENTORY.items()
            if any(s not in mp for s in strs)}


def dump_inventory(path: Path) -> None:
    """Simpan inventaris string per gambar sebagai JSON."""
    path.write_text(
        json.dumps({k: sorted(v) for k, v in sorted(INVENTORY.items())}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
