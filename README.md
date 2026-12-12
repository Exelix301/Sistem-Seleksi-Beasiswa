# SPK Beasiswa UHO: Logistic Regression, AdaBoost, Forward Chaining, Certainty Factor

Proyek UAS Kecerdasan Buatan. Sistem ini **alat bantu**, bukan pengambil keputusan final.

## Struktur

```
beasiswa_uho/
├── data/dataset_beasiswa_model.csv   # dataset (salinan dari lampiran)
├── model.py        # validasi data, preprocessing, 2 model, CV, evaluasi, simpan model, audit bias, grafik
├── rules.py        # forward chaining (2 aturan turunan + 10 aturan) + certainty factor + integrasi
├── app.py          # antarmuka Streamlit
├── tests/test_rules.py
├── models/         # best_model.joblib (pipeline lengkap), preprocessor.joblib, model_meta.json
├── outputs/        # metrics.json, cv_results.csv, confusion_matrix.png, roc_curve.png, architecture.png, dll.
├── requirements.txt
└── README.md
```

## Cara menjalankan

```bash
pip install -r requirements.txt
python model.py            # melatih, mengevaluasi, menulis outputs/ dan models/ (seed 42)
pytest -q                  # menguji aturan dan kombinasi CF
streamlit run app.py       # membuka aplikasi
```

Versi yang dipakai saat pengembangan dicatat di `outputs/metrics.json` (bagian `meta.versi`).

## Keluaran di `outputs/`

| Berkas | Isi |
|---|---|
| `data_report.json` | jumlah baris, tipe data, missing, duplikat, distribusi target, baris yang dikeluarkan (kosong bila tidak ada) |
| `metrics.json` | metrik CV dan data uji kedua model, CI bootstrap 95%, ringkasan sistem hibrida |
| `cv_results.csv` | seluruh hasil GridSearchCV 5-fold untuk kedua model |
| `confusion_matrix.png`, `roc_curve.png` | evaluasi data uji |
| `feature_importance.csv/.png` | koefisien Logistic Regression dan importance AdaBoost (asosiasi, bukan kausalitas) |
| `hybrid_decisions_test.csv` | CF model, CF aturan, CF akhir, keputusan, aturan aktif per mahasiswa uji |
| `audit_bias.csv` | agregat per jenis kelamin, agama, kabupaten (prediksi out-of-fold) |
| `rules_table.csv` | tabel aturan untuk dokumentasi |
| `architecture.png` | diagram arsitektur sistem |

## Metodologi singkat

* Fitur: 15 kolom. `id_mahasiswa` dan `audit_*` tidak pernah menjadi fitur (dijaga oleh `assert` di `model.py`).
  `angkatan`, `usia`, `jumlah_sks_diambil` (bila ada) hanya diperiksa; `kabupaten_asal` hanya untuk audit.
* Split stratified 70:30, `random_state=42`. Rasio 70:30 dipilih agar data uji memuat 23 penerima (80:20 hanya 16).
* Imputer dan scaler hanya di-fit pada data latih/lipatan latih di dalam `Pipeline` (tanpa kebocoran).
* Logistic Regression: imputer → StandardScaler → LR (L2, `class_weight='balanced'`), grid `C` = 10⁻³…10³ (13 nilai).
* AdaBoost: imputer → AdaBoost dengan pohon dangkal (`class_weight='balanced'`), tanpa scaling karena pohon tidak
  peka skala. Grid: `n_estimators` {25,50,100,200}, `learning_rate` {0,1; 0,5; 1,0}, `max_depth` {1,2,3}.
  Pohon dangkal menjaga weak learner tetap lemah; learning rate kecil dengan jumlah estimator banyak biasanya lebih
  tahan overfitting pada data kecil.
* GridSearchCV stratified 5-fold, skor seleksi F1 kelas penerima. **Model terbaik dipilih dari CV, bukan data uji.**
* Ambang klasifikasi model 0,5 (tidak dituning).

## Sistem aturan dan CF

Fakta dasar diturunkan dari data memakai ambang di `rules.THRESHOLDS`. Forward chaining mengaktifkan aturan
berulang sampai tidak ada aturan baru; fakta turunan (`ekonomi_rendah`, `ortu_bercerai`) dipakai aturan berikutnya.

* CF kontribusi aturan = CF aturan × min(CF fakta anteseden).
* Kombinasi dua CF (MYCIN): keduanya ≥ 0 → `CF1 + CF2(1 − CF1)`; keduanya ≤ 0 → `CF1 + CF2(1 + CF1)`;
  berbeda tanda → `(CF1 + CF2) / (1 − min(|CF1|, |CF2|))`. Aturan pelemah (cuti, IP semester rendah, IPK rendah)
  memakai CF negatif. Rumus ini komutatif dan asosiatif (diuji), jadi urutan aturan tidak memengaruhi hasil.
* Integrasi: `CF_model = 2p − 1` (p = probabilitas model; 0,5 netral) digabung dengan CF aturan memakai rumus yang
  sama. Keputusan: CF akhir ≥ 0,30 → *Layak dipertimbangkan*; ≤ −0,30 → *Belum layak*; selain itu →
  *Perlu pertimbangan tambahan*.

Daftar aturan lengkap ada di `outputs/rules_table.csv` dan tab "Tentang" aplikasi.

## Catatan dataset dan asumsi (mohon dikonfirmasi)

1. Kode penghasilan 0–7 **diasumsikan naik seiring penghasilan**; "rendah" = kode ≤ 2 (`penghasilan_rendah_maks`).
   Pemetaan kode ke rupiah tidak ada di data.
2. `orang_tua_menikah = 0` selalu terjadi bila ada orang tua yang meninggal; sisanya (37 baris) diperlakukan sebagai
   "bercerai/tidak bersama" dengan CF 0,70 pada aturan D2, karena data tidak membedakan sebabnya.
3. Ambang IPK (tinggi ≥ 3,50; memadai ≥ 3,25; IP semester rendah < 2,75), semua CF aturan, dan ambang keputusan adalah
   usulan penulis, **belum divalidasi terhadap kriteria resmi beasiswa UHO**. IPK 3,25 sama dengan nilai terendah
   penerima pada data.
4. Dataset kecil (582 baris, 78 penerima = 13,4%) dengan data uji hanya 23 penerima, sehingga metrik berfluktuasi
   besar (lihat CI bootstrap di `metrics.json`). Draf paper Anda sudah menyebut kemungkinan data bersifat sintetis;
   laporkan hasilnya sebagai simulasi kecuali asal data terverifikasi.
5. Baris tidak dihapus bila tidak bermasalah. Bila ada baris dikeluarkan, ia tercatat di `data_report.json`.
6. Audit bias bersifat deskriptif (bukan uji statistik) dan kelompok kecil (mis. agama minoritas) tidak andal.
