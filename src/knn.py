"""K-Nearest Neighbors: 2 skenario fitur x 2 cara split.

Skenario:
    S1 = MFCC saja (26 fitur)      S2 = semua fitur (32 fitur)

Alur tiap kombinasi (skenario, split):
    1. Bagi data -> latih / validasi / uji (sama persis dengan Gaussian NB)
    2. Standardisasi z-score, dihitung HANYA dari data latih.
       Penting untuk K-NN: tanpa ini fitur berskala besar (mis. centroid ~ ribuan Hz)
       akan mendominasi jarak dan fitur kecil (mis. ZCR ~ 0,1) hampir tidak berpengaruh.
    3. Coba semua kombinasi k x jarak x bobot, pilih yang akurasi validasinya tertinggi
    4. Latih ulang pada data latih, nilai SEKALI pada data uji

Contoh:
    python src/knn.py
"""
import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from config import REPORTS, FIGURES, KNN_K, KNN_METRIK, KNN_BOBOT
from dataset import muat_fitur, pilih_kolom
from evaluate import hitung_metrik, laporan_per_kelas, gambar_confusion
from splits import SPLITS

SKENARIO = {"S1": "mfcc", "S2": "semua"}


def jalankan(df, skenario, nama_split):
    himpunan = SKENARIO[skenario]
    kolom = pilih_kolom(df, himpunan)
    latih, val, uji = SPLITS[nama_split](df)

    # Standardisasi: rata-rata dan simpangan baku hanya dari data latih
    scaler = StandardScaler().fit(latih[kolom])
    X_latih, X_val, X_uji = (scaler.transform(d[kolom]) for d in (latih, val, uji))
    y_latih, y_val, y_uji = latih["classID"], val["classID"], uji["classID"]

    # Pilih k, jarak, dan bobot dari akurasi pada data validasi
    log = []
    for k, metrik, bobot in itertools.product(KNN_K, KNN_METRIK, KNN_BOBOT):
        model = KNeighborsClassifier(n_neighbors=k, metric=metrik, weights=bobot)
        model.fit(X_latih, y_latih)
        log.append({"skenario": skenario, "split": nama_split, "k": k,
                    "metrik": metrik, "bobot": bobot,
                    "akurasi_validasi": accuracy_score(y_val, model.predict(X_val))})
    log = pd.DataFrame(log)
    terbaik = log.loc[log["akurasi_validasi"].idxmax()]
    k, metrik, bobot = int(terbaik["k"]), terbaik["metrik"], terbaik["bobot"]

    # Latih ulang dengan parameter terbaik, nilai sekali pada data uji
    model = KNeighborsClassifier(n_neighbors=k, metric=metrik, weights=bobot)
    model.fit(X_latih, y_latih)
    y_pred = model.predict(X_uji)

    # Simpan confusion matrix, laporan per kelas, dan prediksi tiap klip uji
    tag = f"{skenario}_{nama_split}"
    gambar_confusion(y_uji, y_pred,
                     f"K-NN {skenario} ({himpunan}), split {nama_split}, "
                     f"k={k}, {metrik}, {bobot}",
                     FIGURES / f"cm_knn_{tag}.png")
    (REPORTS / f"laporan_kelas_knn_{tag}.txt").write_text(
        laporan_per_kelas(y_uji, y_pred), encoding="utf-8")
    uji.assign(prediksi=y_pred).to_csv(REPORTS / f"prediksi_knn_{tag}.csv", index=False)

    hasil = {"skenario": skenario, "model": "K-NN", "fitur": himpunan,
             "split": nama_split, "jumlah_fitur": len(kolom),
             "n_latih": len(latih), "n_validasi": len(val), "n_uji": len(uji),
             "k": k, "metrik": metrik, "bobot": bobot,
             "akurasi_validasi": terbaik["akurasi_validasi"],
             **hitung_metrik(y_uji, y_pred)}
    return hasil, log


def gambar_tuning(log):
    """Grafik akurasi validasi terhadap k, satu panel per (skenario, split)."""
    kombinasi = list(itertools.product(SKENARIO, SPLITS))
    fig, axes = plt.subplots(1, len(kombinasi), figsize=(4 * len(kombinasi), 3.6), sharey=True)
    for ax, (skenario, nama_split) in zip(axes, kombinasi):
        bagian = log[(log["skenario"] == skenario) & (log["split"] == nama_split)]
        for (metrik, bobot), g in bagian.groupby(["metrik", "bobot"]):
            ax.plot(g["k"], g["akurasi_validasi"], marker="o", markersize=3,
                    label=f"{metrik}, {bobot}")
        ax.set_title(f"{skenario}, split {nama_split}", fontsize=10)
        ax.set_xlabel("k")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Akurasi validasi")
    axes[0].legend(fontsize=7)
    fig.suptitle("Tuning K-NN: akurasi validasi untuk tiap k", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES / "tuning_knn.png", dpi=150)
    plt.close(fig)


def main():
    df = muat_fitur()
    REPORTS.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)

    hasil, logs = [], []
    for skenario, nama_split in itertools.product(SKENARIO, SPLITS):
        h, log = jalankan(df, skenario, nama_split)
        hasil.append(h)
        logs.append(log)
        print(f"{skenario} | split {nama_split:5s} | akurasi {h['akurasi']:.3f} | "
              f"F1 macro {h['f1_macro']:.3f} | k={h['k']}, {h['metrik']}, {h['bobot']}")

    log = pd.concat(logs, ignore_index=True)
    pd.DataFrame(hasil).to_csv(REPORTS / "hasil_knn.csv", index=False)
    log.to_csv(REPORTS / "log_tuning_knn.csv", index=False)
    gambar_tuning(log)
    print("Tersimpan di", REPORTS)


if __name__ == "__main__":
    main()
