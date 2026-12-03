# Hipotesis ablasi noise (ditulis SEBELUM data noise > 0 pada ablasi dibangkitkan)

Tanggal-waktu penulisan (UTC): 2026-10-14T14:03Z, sebelum menjalankan
`scripts/run_ablation_noise.py`.

**Status jujur:** hipotesis ini ditulis setelah hasil ablasi noise 0% diketahui (H1-H3 pada
Section 3.8), sehingga bersifat *terinformasi*, bukan registrasi buta. Hal yang dikunci di sini
adalah arah prediksi, uji statistik, dan aturan keputusan untuk level noise 5, 10, dan 20%.

## Desain
- Varian: baseline, no_deep, locked_deep, random_deep_3 (definisi identik dengan Section 2.10).
- Level noise: 5, 10, 20% (multiplikatif Gaussian, prosedur Notebook 3 / `build_noise_datasets`).
- Seed: 1001-1030 (SeedSequence); 6 algoritma; hiperparameter seed 42 per level noise
  (`trained_models_summary.pkl`), tidak dituning ulang untuk varian ablasi.
- Metrik primer: F1-macro rerata 6 algoritma per seed (n = 30 pasangan seed).
- Metrik sekunder: recall Granite, laju Andesite->Granite, laju Granite->Andesite.
- Uji: Wilcoxon signed-rank berpasangan per seed; bootstrap 95% CI (10.000);
  Holm pada keluarga 6 algoritma per kontras per level noise. alpha = 0,05.

## Hipotesis (arah ditentukan sebelumnya)
- **N1 (atenuasi):** kenaikan F1 varian no_deep terhadap baseline mengecil seiring noise,
  yaitu selisih(20%) < selisih(0%).
- **N2 (pergeseran kesalahan terkunci):** pergeseran kesalahan locked_deep (recall Granite turun,
  Granite->Andesite naik terhadap baseline) tetap ada pada 5% dan 10%, dan melemah pada 20%.
- **N3 (kontrol acak):** locked_deep tidak lebih baik daripada random_deep_3 pada semua level noise
  (konsisten dengan penolakan H3 pada noise 0%). Dianggap terdukung bila selisih F1 pooled
  locked - random <= 0 atau tidak signifikan setelah Holm.
- **N4 (stabilitas peringkat):** korelasi Spearman peringkat algoritma (varian vs baseline)
  >= 0,7 pada setiap level noise.

## Aturan keputusan
- Terdukung bila arah sesuai dan CI bootstrap pooled tidak memuat 0 (N1, N2) atau kriteria N3/N4 terpenuhi.
- Tidak terdukung bila arah berlawanan atau CI memuat 0. Hasil tidak disaring; semua dilaporkan.
- Tidak ada hipotesis tambahan setelah melihat data. Analisis tambahan diberi label eksploratori.

## Keterbatasan yang diakui sejak awal
- 5,000 Ohm.m (locked_deep) dekat batas atas Andesite / batas bawah Granite.
- random_deep_3 dibatasi litologi != target (label dengan eksklusi).
- Hiperparameter tidak dituning ulang per varian.
