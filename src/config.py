"""Pengaturan terpusat proyek."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "UrbanSound8K"
DATA_PROCESSED = ROOT / "data" / "processed"
FEATURES_CSV = DATA_PROCESSED / "features.csv"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

# --- Parameter ekstraksi fitur audio ---
SAMPLE_RATE = 22050   # semua klip diubah ke 22.050 Hz, mono
CLIP_SECONDS = 4      # klip UrbanSound8K maksimal 4 detik
N_MFCC = 13           # jumlah koefisien MFCC yang dipakai
MIN_SAMPLES = 2048    # klip lebih pendek dari ini di-pad nol (ukuran jendela FFT)

# --- Pembagian data ---
RANDOM_STATE = 42             # supaya hasil acak selalu sama
TRAIN_FOLDS = [1, 2, 3, 4, 5, 6, 7]   # sekitar 70%
VAL_FOLDS = [10]                      # sekitar 10%, untuk memilih parameter
TEST_FOLDS = [8, 9]                   # sekitar 20%, dipakai sekali di akhir
RANDOM_TEST_SIZE = 0.20
RANDOM_VAL_SIZE = 0.10

CLASS_NAMES = {
    0: "air_conditioner", 1: "car_horn", 2: "children_playing",
    3: "dog_bark", 4: "drilling", 5: "engine_idling",
    6: "gun_shot", 7: "jackhammer", 8: "siren", 9: "street_music",
}

# --- Kandidat parameter Gaussian NB ---
GNB_VAR_SMOOTHING = [1e-9, 1e-8, 1e-7]

# --- Kandidat parameter K-NN ---
KNN_K = [1, 3, 5, 7, 9, 11, 15, 21, 31]       # k ganjil supaya voting jarang seri
KNN_METRIK = ["euclidean", "manhattan"]        # cara menghitung jarak
KNN_BOBOT = ["uniform", "distance"]            # uniform: tiap tetangga 1 suara; distance: makin dekat makin berat