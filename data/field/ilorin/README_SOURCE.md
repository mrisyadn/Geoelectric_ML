# Data lapangan Ilorin (sumber pihak ketiga)

Notebook 11 (`notebooks/11_field_transfer_ilorin.ipynb`) memakai 85 sounding Schlumberger
terbuka dari:

> Raji, W.O. and Abdulkadir, K.A., 2020. Geo-resistivity data set for groundwater aquifer
> exploration in the basement complex terrain of Nigeria, West Africa. *Data in Brief*, 31,
> 105975. DOI: 10.1016/j.dib.2020.105975

Data ini **tidak diredistribusi** di repositori ini, karena informasi lisensi pada sumbernya
tidak seragam (artikel Data in Brief: CC BY 4.0; rekaman Mendeley Data, DOI 10.17632/mph6p2f2xn.1:
CC BY-NC 3.0). Unduh dari sumber asli, lalu letakkan dua berkas berikut di folder ini
(`data/field/ilorin/`). Di Google Colab, unggah keduanya ke
`/content/Geoelectric_ML/data/field/ilorin/` sebelum menjalankan Notebook 11.

| Berkas yang dibaca kode | SHA-256 berkas yang dipakai pada penelitian ini |
|---|---|
| `vesdata.xlsx` | `b8524c7ec0430b4400edb15254d28df8e6a0a84647b80521a286ec71426a97a8` |
| `Appendix_II_coordinates_XY.xlsx` | `3ca78800f2237d3527635e81cbb31e3170da68130749b3af815bc23e565cee12` |

Tata letak yang diharapkan (`src/geoelectric_ml/field_transfer.py::load_ilorin_ves`):

- `vesdata.xlsx`: kolom `Half AB` (AB/2, m) diikuti satu kolom per stasiun (`VES1` ... `VES85`).
  Dua header ganda pada berkas sumber (`VES31`, `VES58`) diperlakukan sebagai `VES32` dan `VES59`
  berdasarkan berkas koordinat; ini asumsi yang perlu dikonfirmasi terhadap publikasi sumber.
- `Appendix_II_coordinates_XY.xlsx`: kolom `VES Number`, `Easting (min)`, `Northing (min)`.

Verifikasi berkas Anda (Linux/macOS: `sha256sum vesdata.xlsx`; Windows PowerShell:
`Get-FileHash vesdata.xlsx -Algorithm SHA256`). Berkas turunan hasil penelitian ini
(`data/field/ilorin_predictions_per_station.csv`) disertakan dengan atribusi kepada sumber di atas.
