#!/usr/bin/env python3
"""Isi placeholder repositori Geoelectric_ML sebelum push ke GitHub dan Zenodo.

Dasar
-----
Repositori memuat nilai sementara (placeholder) untuk username GitHub, nama pemegang
hak cipta, metadata penulis, dan baris kontak. Skrip ini menggantinya sekaligus di
semua berkas teks (notebook, skrip, README, LICENSE, CITATION.cff, .zenodo.json)
sehingga tidak ada yang terlewat. Daftar token ada pada konstanta ``TOKEN_*`` di bawah;
token disusun dari potongan string agar skrip ini sendiri tidak terdeteksi oleh
pemeriksaan ``git grep`` pada panduan.

Parameter
---------
--username     Username GitHub (huruf, angka, tanda hubung).
--family       Nama belakang (untuk CITATION.cff dan .zenodo.json).
--given        Nama depan.
--affiliation  Afiliasi lengkap.
--email        Opsional; ditulis pada baris kontak README bila diberikan.
--root         Folder akar repositori (default: induk folder skrip ini).
--dry-run      Tampilkan berkas yang akan diubah tanpa menulis apa pun.

Output
------
Daftar berkas yang diubah dan jumlah token yang tersisa. Kode keluar 0 bila tidak ada
token tersisa (atau pada --dry-run), 1 bila masih ada, 2 bila argumen/berkas bermasalah.

Asumsi dan keterbatasan
-----------------------
* Penggantian berupa teks biasa pada berkas UTF-8; akhir baris asli dipertahankan.
* Berkas ``.json``/``.ipynb`` divalidasi dengan ``json.loads`` sebelum ditulis, sehingga
  notebook tidak rusak. Nilai disisipkan dengan escape JSON (aman untuk tanda kutip).
* Idempoten: menjalankan ulang tidak mengubah apa pun.
* Folder ``data``, ``figures``, ``tables``, ``paper`` dan folder cache dilewati.
* Kompleksitas O(total ukuran berkas teks). Hanya pustaka standar Python >= 3.9.

Contoh
------
    python scripts/set_placeholders.py --username budi-geo --family Santoso --given Budi \\
        --affiliation "Program Studi Fisika, FMIPA, Universitas Sriwijaya" --dry-run
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

LOGGER = logging.getLogger("set_placeholders")

# Token disusun dari potongan agar skrip ini tidak cocok dengan pola pemeriksaan di panduan.
TOKEN_USER = "USER" + "NAME"
TOKEN_OWNER = "[Nama " + "Anda]"
TOKEN_FAMILY = "REPLACE" + "_FAMILY_NAME"
TOKEN_GIVEN = "REPLACE" + "_GIVEN_NAMES"
TOKEN_AFFIL = "REPLACE" + "_AFFILIATION"
TOKEN_CONTACT = "*(Isi deng" + "an nama, afiliasi, dan email Anda)*"
README_NOTE_RE = re.compile(r"^.*ganti `" + TOKEN_USER + r"` dengan username GitHub.*\n", re.MULTILINE)

TEXT_SUFFIXES = frozenset({".md", ".ipynb", ".py", ".cff", ".json", ".txt", ".yml", ".yaml"})
TEXT_FILENAMES = frozenset({"LICENSE"})
SKIP_DIRS = frozenset(
    {".git", ".venv", "venv", "env", "__pycache__", ".ipynb_checkpoints", ".pytest_cache",
     "paper", "data", "figures", "tables"}
)
GH_NAME_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38}$")
LEFTOVER_TOKENS = (TOKEN_USER, TOKEN_OWNER, TOKEN_FAMILY, TOKEN_GIVEN, TOKEN_AFFIL, TOKEN_CONTACT)


@dataclass(frozen=True)
class Values:
    """Nilai pengganti placeholder."""

    username: str
    family: str
    given: str
    affiliation: str
    email: str = ""


def json_escape(value: str) -> str:
    """Escape ``value`` untuk disisipkan di dalam string berkutip ganda (JSON/YAML)."""
    return json.dumps(value, ensure_ascii=False)[1:-1]


def apply_replacements(text: str, filename: str, values: Values) -> str:
    """Terapkan semua penggantian pada ``text`` dan kembalikan teks baru."""
    text = README_NOTE_RE.sub("", text)
    text = text.replace(TOKEN_USER, values.username)
    text = text.replace(TOKEN_OWNER, f"{values.given} {values.family}")
    text = text.replace(
        f"{TOKEN_FAMILY}, {TOKEN_GIVEN}", f"{json_escape(values.family)}, {json_escape(values.given)}"
    )
    text = text.replace(TOKEN_FAMILY, json_escape(values.family))
    text = text.replace(TOKEN_GIVEN, json_escape(values.given))
    text = text.replace(TOKEN_AFFIL, json_escape(values.affiliation))
    if filename == "README.md":
        contact = f"{values.given} {values.family}, {values.affiliation}"
        if values.email:
            contact += f" ({values.email})"
        text = text.replace(TOKEN_CONTACT, contact)
    return text


def iter_text_files(root: Path, self_path: Path):
    """Hasilkan berkas teks yang relevan di bawah ``root`` (folder besar dilewati)."""
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if path.resolve() == self_path:
                continue
            if path.suffix in TEXT_SUFFIXES or name in TEXT_FILENAMES:
                yield path


def read_text(path: Path) -> str:
    """Baca berkas UTF-8 tanpa mengubah akhir baris."""
    with open(path, encoding="utf-8", newline="") as handle:
        return handle.read()


def write_text(path: Path, text: str) -> None:
    """Tulis berkas UTF-8 tanpa mengubah akhir baris."""
    with open(path, "w", encoding="utf-8", newline="") as handle:
        handle.write(text)


def count_leftovers(root: Path, self_path: Path) -> dict[str, int]:
    """Hitung token placeholder yang masih ada per berkas."""
    found: dict[str, int] = {}
    for path in iter_text_files(root, self_path):
        try:
            text = read_text(path)
        except UnicodeDecodeError:
            continue
        total = sum(text.count(token) for token in LEFTOVER_TOKENS)
        if total:
            found[str(path.relative_to(root))] = total
    return found


def run(root: Path, values: Values, dry_run: bool) -> int:
    """Jalankan penggantian; kembalikan kode keluar."""
    self_path = Path(__file__).resolve()
    changed = 0
    for path in iter_text_files(root, self_path):
        try:
            original = read_text(path)
        except UnicodeDecodeError:
            LOGGER.warning("Dilewati (bukan UTF-8): %s", path)
            continue
        updated = apply_replacements(original, path.name, values)
        if updated == original:
            continue
        if path.suffix in {".json", ".ipynb"}:
            try:
                json.loads(updated)
            except json.JSONDecodeError as exc:
                LOGGER.error("Hasil tidak valid JSON, berkas TIDAK ditulis: %s (%s)", path, exc)
                return 2
        changed += 1
        LOGGER.info("%s %s", "AKAN DIUBAH" if dry_run else "DIUBAH", path.relative_to(root))
        if not dry_run:
            write_text(path, updated)
    LOGGER.info("Total berkas %s: %d", "yang akan diubah" if dry_run else "yang diubah", changed)
    if dry_run:
        return 0
    leftovers = count_leftovers(root, self_path)
    for name, count in leftovers.items():
        LOGGER.warning("Token tersisa: %s (%d)", name, count)
    if leftovers:
        return 1
    LOGGER.info("OK: tidak ada placeholder tersisa.")
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    """Baca argumen baris perintah."""
    parser = argparse.ArgumentParser(description="Isi placeholder repositori Geoelectric_ML.")
    parser.add_argument("--username", required=True, help="username GitHub")
    parser.add_argument("--family", required=True, help="nama belakang")
    parser.add_argument("--given", required=True, help="nama depan")
    parser.add_argument("--affiliation", required=True, help="afiliasi lengkap")
    parser.add_argument("--email", default="", help="opsional, untuk baris kontak README")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--dry-run", action="store_true", help="hanya tampilkan perubahan")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Titik masuk skrip."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if not GH_NAME_RE.match(args.username):
        LOGGER.error("Username GitHub tidak valid: %r", args.username)
        return 2
    if not args.root.is_dir():
        LOGGER.error("Folder root tidak ditemukan: %s", args.root)
        return 2
    values = Values(args.username, args.family.strip(), args.given.strip(),
                    args.affiliation.strip(), args.email.strip())
    return run(args.root.resolve(), values, args.dry_run)


if __name__ == "__main__":
    sys.exit(main())
