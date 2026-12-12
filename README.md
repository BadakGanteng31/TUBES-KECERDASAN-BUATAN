# Klasifikasi Suara Lingkungan Perkotaan Berbasis Fitur MFCC

Perbandingan **Gaussian Naïve Bayes** dan **K-NN** pada dataset UrbanSound8K, dengan evaluasi bebas kebocoran data (pembagian per fold dibandingkan dengan pembagian acak).

Tugas Besar Kecerdasan Buatan, Teknik Komputer, Telkom University.
Dosen: Dr. Budhi Irawan, S.Si., M.T.
Anggota: Deftrian Wicaksana, Yosafat Adventio.

## Tujuan

1. Mengekstrak fitur MFCC dan fitur sederhana lain dari klip suara perkotaan.
2. Membandingkan Gaussian NB dan K-NN pada 4 skenario (2 himpunan fitur x 2 cara pembagian data).
3. Menunjukkan pengaruh kebocoran data: klip dari rekaman yang sama bisa jatuh ke data latih dan uji bila data dibagi acak.
4. Menganalisis kelas yang sering tertukar.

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
src/analisis_kesalahan.py  pasangan kelas yang sering tertukar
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
python src/analisis_kesalahan.py --prediksi reports/prediksi_gnb_S1_fold.csv --nama gnb_S1_fold
```

## Hasil sementara (Gaussian NB, data uji)

| Skenario | Split | Akurasi | Precision | Recall | F1 |
|---|---|---|---|---|---|
| S1 | fold | 0,479 | 0,500 | 0,489 | 0,475 |
| S1 | acak | 0,471 | 0,495 | 0,479 | 0,461 |
| S2 | fold | 0,504 | 0,514 | 0,510 | 0,496 |
| S2 | acak | 0,483 | 0,517 | 0,493 | 0,476 |

Pasangan kelas yang paling sering tertukar (S1, split fold): air_conditioner dan engine_idling (129 kesalahan), drilling dan jackhammer (73), children_playing dan street_music (68).
Detail ada di `reports/analisis_kesalahan_*.txt`.

Hasil K-NN dan perbandingan akhir: **belum dikerjakan** (Bagian B).

## Status pengerjaan

| Bagian | Isi | Status |
|---|---|---|
| A | Setup, eksplorasi data, ekstraksi fitur, split, standardisasi, Gaussian NB, analisis kesalahan | Selesai |
| B | K-NN dan tuning k/jarak, perbandingan 4 skenario, grafik, notebook Colab, analisis K-NN | Belum dikerjakan |

## Kontribusi anggota

Pembagian kerja kode dilakukan berurutan. Bagian di bawah diisi sesuai riwayat commit saat pengerjaan selesai.

- **Deftrian Wicaksana**: Bagian A (lihat daftar di atas).
- **Yosafat Adventio**: Bagian B. *(diisi oleh Yosafat setelah selesai)*