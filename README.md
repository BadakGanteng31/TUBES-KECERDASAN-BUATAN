# Klasifikasi Suara Lingkungan Perkotaan Berbasis Fitur MFCC

Perbandingan **Gaussian Naïve Bayes** dan **K-NN** pada dataset UrbanSound8K, dengan evaluasi bebas kebocoran data (pembagian per fold dibandingkan dengan pembagian acak).

Tugas Besar Kecerdasan Buatan, Teknik Komputer, Telkom University.

Dosen: Dr. Budhi Irawan, S.Si., M.T.

Anggota:

- Deftrian Dwi Wicaksana (101032400244)
- Yosafat Adventio Djentoe (101032400030)

## Tujuan

1. Mengekstrak fitur MFCC dan fitur sederhana lain dari klip suara perkotaan.
2. Membandingkan Gaussian NB dan K-NN pada 4 skenario (2 himpunan fitur x 2 cara pembagian data).
3. Menunjukkan pengaruh kebocoran data: klip dari rekaman yang sama bisa jatuh ke data latih dan uji bila data dibagi acak.
4. Menganalisis kelas yang sering tertukar.

## Tautan

- Laporan: [Laporan_TubesAI_Kel.1](https://telkomuniversityofficial-my.sharepoint.com/:w:/g/personal/deftriandwiwicaksana_student_telkomuniversity_ac_id/cQqV72dz-i78QqEWw2wSEnhHEgUDj_whgrKkfI_I7zkFcDBWFw)
- Video presentasi: menyusul

## Dataset

UrbanSound8K: 8.732 klip suara (maks. 4 detik), 10 kelas, 10 fold bawaan.
Sumber resmi: https://zenodo.org/records/1203745 (lisensi CC BY-NC).
Dataset **tidak** disimpan di repo ini. Unduh sendiri, lalu letakkan di `data/raw/UrbanSound8K/`.

Referensi: J. Salamon, C. Jacoby, J. P. Bello, "A Dataset and Taxonomy for Urban Sound Research," ACM Multimedia, 2014, hlm. 1041-1044.

## Fitur (32 per klip)

| Kelompok | Jumlah | Keterangan |
|---|---|---|
| MFCC | 26 | 13 koefisien x (rata-rata, simpangan baku) |
| Zero-crossing rate | 2 | rata-rata, simpangan baku |
| RMS | 2 | rata-rata, simpangan baku |
| Spectral centroid | 2 | rata-rata, simpangan baku |

Pengaturan librosa bawaan: 22.050 Hz, mono, maks. 4 detik, n_fft 2048, hop 512.
Hasil ekstraksi tersimpan di `data/processed/features.csv`.

## Skenario evaluasi

| Skenario | Fitur |
|---|---|
| S1 | MFCC saja (26) |
| S2 | MFCC + ZCR + RMS + centroid (32) |

Dua cara pembagian data, masing-masing latih / validasi / uji:

| Split | Latih | Validasi | Uji | Ukuran (latih/val/uji) |
|---|---|---|---|---|
| `fold` | fold 1-7 | fold 10 | fold 8-9 | 6273 / 837 / 1622 |
| `acak` | 70% | 10% | 20% (stratifikasi, seed 42) | 6111 / 874 / 1747 |

Standardisasi (z-score) dihitung **hanya dari data latih**. Hiperparameter dipilih dengan data validasi, data uji dipakai sekali di akhir.
Metrik: akurasi, precision, recall, F1 (macro). Macro dipakai karena kelas tidak seimbang.

## Struktur folder

```
data/raw/            dataset asli (tidak ikut repo)
data/processed/      features.csv
src/config.py        path, konstanta, pembagian fold, nama kelas
src/explore_data.py  distribusi kelas per fold
src/features.py      ekstraksi 32 fitur dari satu klip
src/extract_features.py  ekstraksi seluruh dataset -> features.csv
src/dataset.py       memuat fitur, memilih kolom (S1/S2)
src/splits.py        split per fold dan split acak
src/evaluate.py      metrik dan confusion matrix (dipakai bersama)
src/gaussian_nb.py   Gaussian NB, 4 skenario
src/knn.py           K-NN, 4 skenario, tuning k / jarak / bobot
src/bandingkan.py    perbandingan kedua model, kebocoran data, F1 per kelas
src/analisis_kesalahan.py  pasangan kelas yang sering tertukar
notebooks/           notebook Colab untuk menjalankan semua eksperimen
reports/             tabel, laporan per kelas, prediksi
reports/figures/     grafik dan confusion matrix
```

## Cara menjalankan

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

python src/explore_data.py
python src/extract_features.py        # lama; bisa dilanjutkan bila terhenti
python src/gaussian_nb.py
python src/knn.py
python src/bandingkan.py
python src/analisis_kesalahan.py --prediksi reports/prediksi_gnb_S1_fold.csv --nama gnb_S1_fold
python src/analisis_kesalahan.py --prediksi reports/prediksi_knn_S2_fold.csv --nama knn_S2_fold
```
Versi yang dipakai: Python 3.14.7, scikit-learn 1.10.0, NumPy 2.5.5, pandas 3.1.2, Matplotlib 3.11.2, librosa 1.0.1.

`features.csv` sudah ada di repo, jadi `knn.py` dan `bandingkan.py` bisa langsung dijalankan tanpa dataset audio.

Di Google Colab: buka `notebooks/tubes_kecerdasan_buatan.ipynb`, lalu jalankan semua sel.

## Hasil Gaussian NB (data uji)

| Skenario | Split | Akurasi | Precision | Recall | F1 |
|---|---|---|---|---|---|
| S1 | fold | 0,479 | 0,500 | 0,489 | 0,475 |
| S1 | acak | 0,471 | 0,495 | 0,479 | 0,461 |
| S2 | fold | 0,504 | 0,514 | 0,510 | 0,496 |
| S2 | acak | 0,483 | 0,517 | 0,493 | 0,476 |

Pasangan kelas yang paling sering tertukar (S1, split fold): air_conditioner dan engine_idling (129 kesalahan), drilling dan jackhammer (73), children_playing dan street_music (68).
Detail ada di `reports/analisis_kesalahan_*.txt`.

## Hasil K-NN (data uji)

Kandidat parameter: k = 1, 3, 5, 7, 9, 11, 15, 21, 31; jarak euclidean atau manhattan; bobot uniform atau distance.
Kombinasi dipilih dari akurasi data validasi (`reports/log_tuning_knn.csv`, grafik `reports/figures/tuning_knn.png`).

| Skenario | Split | k | Jarak | Bobot | Akurasi | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| S1 | fold | 31 | manhattan | distance | 0,545 | 0,582 | 0,543 | 0,542 |
| S1 | acak | 1 | manhattan | uniform | 0,926 | 0,928 | 0,918 | 0,921 |
| S2 | fold | 11 | euclidean | distance | 0,557 | 0,592 | 0,558 | 0,559 |
| S2 | acak | 1 | manhattan | uniform | 0,942 | 0,947 | 0,934 | 0,939 |

Pada split fold, akurasi validasi sudah datar sejak k sekitar 5 (0,58 sampai 0,60), jadi pilihan k di atas itu hampir tidak berpengaruh.

## Perbandingan dan kebocoran data

Grafik: `reports/figures/perbandingan_model.png`, `reports/figures/kebocoran.png`, `reports/figures/f1_per_kelas.png`.

| Skenario | Model | Akurasi fold | Akurasi acak | Selisih (acak - fold) |
|---|---|---|---|---|
| S1 | Gaussian NB | 0,479 | 0,471 | -0,008 |
| S1 | K-NN | 0,545 | 0,926 | +0,381 |
| S2 | Gaussian NB | 0,504 | 0,483 | -0,021 |
| S2 | K-NN | 0,557 | 0,942 | +0,385 |

1. Pada evaluasi yang jujur (split fold), K-NN lebih baik dari Gaussian NB sekitar 5 sampai 7 poin akurasi. Fitur tambahan (S2) sedikit membantu kedua model.
2. Split acak membuat K-NN terlihat jauh lebih bagus (+0,38). Penyebabnya kebocoran data: satu rekaman dipotong menjadi beberapa klip yang mirip, dan pada split acak potongan-potongan itu tersebar ke data latih dan uji. K-NN cukup mencari tetangga terdekat, yang sering adalah potongan dari rekaman yang sama, sehingga k = 1 terpilih dan skornya melonjak.
3. Gaussian NB hampir tidak terpengaruh, karena model ini hanya menyimpan rata-rata dan varians per kelas, bukan contoh data satu per satu.
4. Kesimpulannya, skor split acak tidak boleh dipakai untuk menilai kemampuan model pada rekaman baru.

Pasangan kelas yang paling sering tertukar oleh K-NN (S2, split fold): drilling dan jackhammer (107 kesalahan), children_playing dan street_music (57), air_conditioner dan engine_idling (56).
Detail ada di `reports/analisis_kesalahan_knn_*.txt`.

## Status pengerjaan

| Bagian | Isi | Status |
|---|---|---|
| A | Setup, eksplorasi data, ekstraksi fitur, split, standardisasi, Gaussian NB, analisis kesalahan | Selesai |
| B | K-NN dan tuning k/jarak, perbandingan 4 skenario, grafik, notebook Colab, analisis K-NN | Selesai |

## Kontribusi anggota

- **Deftrian Dwi Wicaksana** (Bagian A): konfigurasi proyek, eksplorasi data, ekstraksi 32 fitur, pembagian data, fungsi evaluasi, Gaussian Naïve Bayes, skrip analisis kesalahan dan hasilnya untuk Gaussian NB, README.
- **Yosafat Adventio Djentoe** (Bagian B): K-NN dan penyetelan parameter, perbandingan model, analisis kebocoran data, hasil analisis kesalahan K-NN, notebook Colab, pembaruan README.