# Panduan GitHub + Zenodo: Geoelectric_ML

Tujuan: kode dan data penelitian terbuka di GitHub, ditambah arsip permanen ber-DOI di Zenodo
yang dapat dikutip pada bagian *Data and Code Availability* naskah.

**Notebook 1-12 tidak perlu dijalankan ulang untuk upload.** Semua hasil (tabel, gambar, data
per-seed) sudah ada di repositori. Yang dijalankan hanya satu skrip kecil (mengisi placeholder)
dan perintah Git.

## Urutan kerja (jangan dibalik)

| # | Di mana | Apa |
|---|---|---|
| 1 | github.com | Buat repositori kosong (Public), catat username |
| 2 | Komputer | Jalankan `scripts/set_placeholders.py` |
| 3 | Komputer | `git add`, cek, `git commit`, `git push` |
| 4 | zenodo.org | Login dengan GitHub, aktifkan repositori (toggle) |
| 5 | github.com | Buat Release `v1.0.0`; Zenodo mengarsipkan dan memberi DOI |
| 6 | Komputer | Tempel DOI ke README, `CITATION.cff`, dan naskah |
| 7 | zenodo.org | (Opsional) unggah model terlatih besar sebagai record terpisah |

Dua aturan Zenodo yang paling sering terlewat:

- Hanya release yang dibuat **setelah** repositori diaktifkan (langkah 4 sebelum langkah 5) yang diarsipkan.
- Record yang sudah terbit bersifat permanen. Nama penulis, lisensi, dan isi repositori harus
  benar **sebelum** langkah 5. Metadata masih bisa diedit belakangan, isi arsip tidak; perbaikan
  isi dilakukan lewat release baru (mis. `v1.0.1`).

Latihan dulu (opsional): Zenodo punya situs uji coba `sandbox.zenodo.org` dengan akun dan DOI
terpisah yang tidak permanen.

## Persiapan satu kali

1. Akun GitHub (github.com/signup). Akun Zenodo: di zenodo.org pilih Log in, lalu Log in with GitHub.
2. Pasang Git (git-scm.com). Cek dengan `git --version`. Pasang juga Python 3.9+ (python.org) untuk skrip langkah 2.
3. Identitas Git (sekali per komputer):
   ```bash
   git config --global user.name "Nama Lengkap Anda"
   git config --global user.email "email-anda@contoh.ac.id"
   ```
   Email ini tampil pada riwayat commit publik. Jika tidak ingin email asli terlihat, pakai alamat
   noreply dari GitHub (Settings, Emails, "Keep my email addresses private").
4. Login saat `git push`: password akun tidak diterima. Pilih satu: **GitHub Desktop** (paling mudah),
   GitHub CLI (`gh auth login`), atau Personal Access Token (Settings, Developer settings,
   Personal access tokens, izin `repo`; token dipakai sebagai password).

## Langkah 1: buat repositori kosong

github.com, tombol "+", New repository. Nama `Geoelectric_ML`, Visibility **Public**. **Jangan**
centang Add a README, .gitignore, atau license (semuanya sudah ada di folder proyek). Klik Create
repository. Catat username Anda (bagian setelah `github.com/` pada URL).

## Langkah 2: isi placeholder

Ekstrak paket, buka terminal di folder `Geoelectric_ML`, lalu jalankan:

```bash
python scripts/set_placeholders.py --username nama-github-anda --family "Nama Belakang" --given "Nama Depan" --affiliation "Program Studi, Fakultas, Universitas"
```

Skrip mengganti username GitHub pada URL clone di 12 notebook dan 5 skrip, nama pada `LICENSE`,
metadata penulis pada `CITATION.cff` dan `.zenodo.json`, serta baris kontak pada README. Tambahkan
`--email alamat@anda` bila ingin email tampil di README, dan `--dry-run` untuk melihat dulu tanpa
mengubah apa pun. Hanya pustaka standar Python yang dipakai. Menjalankannya dua kali aman.

Opsional: jika punya ORCID, aktifkan baris `orcid` pada `CITATION.cff` dan tambahkan
`"orcid": "0000-0000-0000-0000"` pada `.zenodo.json`.

## Langkah 3: commit dan push

```bash
git init
git branch -M main
git add .
git status
```

Periksa `git status`: sekitar 277 berkas (total sekitar 68 MB; berkas terbesar 15 MB). **Tidak boleh**
ada `paper/`, `.pytest_cache/`, atau berkas `.xlsx` (sudah dikecualikan oleh `.gitignore`). Cek sisa
placeholder; perintah ini tidak boleh mencetak apa pun:

```bash
git grep -n -E "USER[N]AME|REPLAC[E]_|\[Nama Anda\]|Isi deng[a]n nama"
```

Lalu:

```bash
git commit -m "Initial release: code, synthetic datasets, per-seed results (Notebooks 1-12)"
git remote add origin https://github.com/nama-github-anda/Geoelectric_ML.git
git push -u origin main
```

Dengan GitHub Desktop: File, Add local repository, pilih folder `Geoelectric_ML` (buat repositori bila
diminta), Commit to main, Publish repository, lalu **hapus centang** "Keep this code private".

Buka `https://github.com/nama-github-anda/Geoelectric_ML` dan pastikan `notebooks/`, `src/`, `data/`
tampil dan folder `paper/` tidak ada. Batas GitHub: peringatan untuk berkas di atas 50 MiB, ditolak di
atas 100 MiB; unggah lewat browser dibatasi 25 MiB per berkas dan tidak praktis untuk ratusan berkas.

## Langkah 4: aktifkan repositori di Zenodo

1. zenodo.org, Log in with GitHub, Authorize.
2. Menu profil (pojok kanan atas), **GitHub**, lalu **Sync now**.
3. Cari `Geoelectric_ML` dan geser toggle sampai aktif (muncul konfirmasi bahwa repositori terhubung
   ke Zenodo).

Jika repositori tidak muncul: klik Sync now lagi, pastikan repositori Public dan Anda pemiliknya.

## Langkah 5: buat Release

**Periksa dulu `.zenodo.json`**: nama penulis dan afiliasi di sana akan tercetak permanen pada record.

github.com/nama-github-anda/Geoelectric_ML, Releases, Draft a new release, Choose a tag, ketik `v1.0.0`,
Create new tag on publish, Release title `v1.0.0`, **Publish release**. Alternatif dengan GitHub CLI:

```bash
gh release create v1.0.0 --title "v1.0.0" --notes "Initial public release"
```

Zenodo memproses otomatis (bisa beberapa menit). Pantau di zenodo.org, menu profil, GitHub, pilih
repositori; klik DOI record setelah selesai. Jika gagal: pilih release tersebut, buka Errors, perbaiki
(biasanya format `.zenodo.json`), commit, lalu buat release baru (`v1.0.1`).

Zenodo membaca metadata dari `.zenodo.json`; jika berkas itu ada, `CITATION.cff` diabaikan oleh Zenodo
(tetap dipakai GitHub untuk tombol "Cite this repository").

## Langkah 6: tempel DOI

Zenodo memberi dua DOI: DOI **versi** (khusus `v1.0.0`; pakai ini di naskah agar hasil dapat
direproduksi persis) dan DOI **konsep** (selalu menunjuk versi terbaru).

- README, di bawah judul: `[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.NOMOR.svg)](https://doi.org/10.5281/zenodo.NOMOR)`
- `CITATION.cff`: aktifkan baris `doi:`.
- Commit dan push. Perubahan ini tidak masuk arsip `v1.0.0`, dan itu tidak masalah; ia ikut pada release berikutnya.
- Naskah (bagian Data and Code Availability):

> The source code, synthetic datasets, per-seed results, and notebooks are openly available at
> https://github.com/nama-github-anda/Geoelectric_ML and archived on Zenodo
> (https://doi.org/10.5281/zenodo.NOMOR; version v1.0.0). The open field VES data used in the transfer
> test are from Raji and Abdulkadir (2020; https://doi.org/10.1016/j.dib.2020.105975) and are not
> redistributed.

## Langkah 7 (opsional): model terlatih besar

`trained_models_all.pkl` (447 MB) tidak ada di paket dan tidak diperlukan untuk upload. Menurut catatan
pipeline, hanya SHAP di Notebook 7 yang memerlukan bobot model; semuanya dapat dibangkitkan ulang dengan
Notebook 5 (training ulang, butuh waktu lama). Jika ingin membagikannya: setelah Notebook 5 selesai,
di zenodo.org klik New upload, unggah berkasnya, isi metadata, tambahkan Related works ke DOI record
software (relasi "is supplement to"), lalu Publish. Cantumkan DOI-nya di README (bagian "Model Terlatih
Berukuran Besar") dan di naskah.

## Data lapangan Ilorin (Notebook 11)

Dua berkas mentah tidak ikut di repositori; alasannya ada di `data/field/ilorin/README_SOURCE.md`
(lisensi di dua sumber resminya tidak seragam). Untuk menjalankan Notebook 11, letakkan keduanya di
`data/field/ilorin/` (di Colab: unggah ke `/content/Geoelectric_ML/data/field/ilorin/`). Jika Anda sudah
memastikan lisensi yang berlaku untuk salinan Anda dan ingin menyertakannya, hapus baris
`data/field/ilorin/*.xlsx` dari `.gitignore` sebelum `git add`.

## Masalah umum

| Gejala | Penyebab dan solusi |
|---|---|
| `git push` meminta password lalu gagal | Password akun tidak diterima. Pakai GitHub Desktop, `gh auth login`, atau Personal Access Token |
| Push ditolak: berkas melebihi 100 MB | Batalkan commit (`git reset --soft HEAD~1`), keluarkan berkasnya (`git rm --cached <berkas>`), tambahkan ke `.gitignore`, commit ulang |
| Repositori tidak muncul di Zenodo | Klik Sync now; pastikan Public dan Anda pemiliknya; tunggu beberapa menit |
| Release tidak diarsipkan Zenodo | Toggle belum aktif saat release dibuat. Aktifkan, lalu buat release baru |
| Release gagal di Zenodo | Buka Errors pada release itu; biasanya `.zenodo.json` salah format. Perbaiki, lalu release baru |
| Salah nama penulis pada record | Edit metadata di Zenodo lalu Publish; isi arsip tidak bisa diganti, gunakan release baru bila isi berubah |
| `git clone` gagal di Colab | Repositori masih Private, atau URL pada `GITHUB_REPO_URL` salah |
| Notebook 11 `FileNotFoundError` | Letakkan dua berkas Ilorin (lihat bagian di atas) |
