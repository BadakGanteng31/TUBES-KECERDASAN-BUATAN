"""Bukti kebocoran data: apakah tetangga terdekat berasal dari rekaman yang sama?

Nama file UrbanSound8K berpola [fsID]-[classID]-[occurrenceID]-[sliceID].wav.
fsID adalah nomor rekaman asal, jadi dua klip dengan fsID sama berasal dari satu rekaman.

Keluaran:
    reports/cek_rekaman.csv
    reports/figures/tuning_knn_kolom.png   grafik tuning 2x2, pas untuk satu kolom laporan

Contoh:
    python src/cek_rekaman.py
"""
import itertools

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from config import REPORTS, FIGURES
from dataset import muat_fitur, pilih_kolom
from splits import SPLITS

SKENARIO = {"S1": "mfcc", "S2": "semua"}


def rekaman(df):
    return df["slice_file_name"].str.split("-").str[0]


def cek(df, skenario, nama_split):
    kolom = pilih_kolom(df, SKENARIO[skenario])
    latih, _, uji = SPLITS[nama_split](df)
    scaler = StandardScaler().fit(latih[kolom])
    nn = NearestNeighbors(n_neighbors=1, metric="manhattan").fit(scaler.transform(latih[kolom]))
    idx = nn.kneighbors(scaler.transform(uji[kolom]), return_distance=False)[:, 0]
    ada = rekaman(uji).isin(set(rekaman(latih)))
    sama = rekaman(latih).values[idx] == rekaman(uji).values
    return {"skenario": skenario, "split": nama_split, "n_uji": len(uji),
            "uji_rekaman_ada_di_latih": int(ada.sum()), "proporsi_ada": ada.mean(),
            "tetangga_rekaman_sama": int(sama.sum()), "proporsi_tetangga_sama": sama.mean()}


def gambar_tuning():
    log = pd.read_csv(REPORTS / "log_tuning_knn.csv")
    fig, axes = plt.subplots(2, 2, figsize=(5, 4.4), sharex=True, sharey=True)
    for ax, (s, sp) in zip(axes.flat, itertools.product(SKENARIO, SPLITS)):
        for (m, b), g in log[(log["skenario"] == s) & (log["split"] == sp)].groupby(["metrik", "bobot"]):
            ax.plot(g["k"], g["akurasi_validasi"], marker="o", markersize=3, label=f"{m}, {b}")
        ax.set_title(f"{s}, split {sp}", fontsize=10)
        ax.grid(alpha=0.3)
    for ax in axes[1]:
        ax.set_xlabel("k")
    for ax in axes[:, 0]:
        ax.set_ylabel("Akurasi validasi")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=9)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    fig.savefig(FIGURES / "tuning_knn_kolom.png", dpi=250)
    plt.close(fig)


def main():
    df = muat_fitur()
    hasil = pd.DataFrame([cek(df, s, sp) for s, sp in itertools.product(SKENARIO, SPLITS)])
    hasil.to_csv(REPORTS / "cek_rekaman.csv", index=False)
    gambar_tuning()
    print("Jumlah rekaman asal:", rekaman(df).nunique())
    print(hasil.to_string(index=False, float_format="%.3f"))


if __name__ == "__main__":
    main()
