"""Perbandingan akhir Gaussian NB dan K-NN pada 4 skenario.

Butuh hasil dari gaussian_nb.py dan knn.py (reports/hasil_gnb.csv, reports/hasil_knn.csv,
dan file prediksi_*.csv).

Keluaran:
    reports/perbandingan.csv           metrik data uji kedua model, 4 skenario
    reports/kebocoran.csv              selisih skor split acak - split fold
    reports/f1_per_kelas.csv           F1 tiap kelas, kedua model, split fold
    reports/figures/perbandingan_model.png
    reports/figures/kebocoran.png
    reports/figures/f1_per_kelas.png

Contoh:
    python src/bandingkan.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from config import REPORTS, FIGURES
from evaluate import LABELS, NAMES

KOLOM = ["skenario", "split", "model", "akurasi", "precision_macro", "recall_macro", "f1_macro"]
WARNA = {"Gaussian NB": "#4c78a8", "K-NN": "#f58518"}
URUTAN_SPLIT = ["fold", "acak"]


def muat_hasil():
    gnb = pd.read_csv(REPORTS / "hasil_gnb.csv")
    knn = pd.read_csv(REPORTS / "hasil_knn.csv")
    df = pd.concat([gnb, knn], ignore_index=True)[KOLOM]
    df["split"] = pd.Categorical(df["split"], URUTAN_SPLIT, ordered=True)
    return df.sort_values(["skenario", "split", "model"]).reset_index(drop=True)


def gambar_perbandingan(df):
    """Batang akurasi dan F1 macro untuk 4 skenario, dua model berdampingan."""
    label = [f"{s}\n{sp}" for s, sp in df[["skenario", "split"]].drop_duplicates().values]
    x = np.arange(len(label))
    lebar = 0.38
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, metrik, judul in zip(axes, ["akurasi", "f1_macro"], ["Akurasi", "F1 macro"]):
        for i, model in enumerate(WARNA):
            nilai = df[df["model"] == model][metrik].values
            batang = ax.bar(x + (i - 0.5) * lebar, nilai, lebar, label=model, color=WARNA[model])
            ax.bar_label(batang, fmt="%.3f", fontsize=7, padding=2)
        ax.set_xticks(x, label)
        ax.set_title(judul)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("Skor pada data uji")
    axes[0].legend()
    fig.suptitle("Gaussian NB vs K-NN pada 4 skenario", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIGURES / "perbandingan_model.png", dpi=150)
    plt.close(fig)


def hitung_kebocoran(df):
    """Selisih skor split acak dikurangi split fold. Positif = acak terlihat lebih bagus."""
    baris = []
    for (skenario, model), g in df.groupby(["skenario", "model"]):
        fold = g[g["split"] == "fold"].iloc[0]
        acak = g[g["split"] == "acak"].iloc[0]
        baris.append({"skenario": skenario, "model": model,
                      "akurasi_fold": fold["akurasi"], "akurasi_acak": acak["akurasi"],
                      "selisih_akurasi": acak["akurasi"] - fold["akurasi"],
                      "f1_fold": fold["f1_macro"], "f1_acak": acak["f1_macro"],
                      "selisih_f1": acak["f1_macro"] - fold["f1_macro"]})
    return pd.DataFrame(baris)


def gambar_kebocoran(bocor):
    label = bocor["skenario"].unique()
    x = np.arange(len(label))
    lebar = 0.38
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, model in enumerate(WARNA):
        nilai = bocor[bocor["model"] == model]["selisih_akurasi"].values
        batang = ax.bar(x + (i - 0.5) * lebar, nilai, lebar, label=model, color=WARNA[model])
        ax.bar_label(batang, fmt="%+.3f", fontsize=8, padding=2)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x, label)
    ax.set_ylabel("Akurasi acak - akurasi fold")
    ax.set_title("Pengaruh kebocoran data (split acak vs per fold)", fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "kebocoran.png", dpi=150)
    plt.close(fig)


def hitung_f1_per_kelas():
    """F1 tiap kelas dari file prediksi, split fold (evaluasi yang jujur)."""
    baris = []
    for model, kode in [("Gaussian NB", "gnb"), ("K-NN", "knn")]:
        for skenario in ["S1", "S2"]:
            pred = pd.read_csv(REPORTS / f"prediksi_{kode}_{skenario}_fold.csv")
            f1 = f1_score(pred["classID"], pred["prediksi"], labels=LABELS,
                          average=None, zero_division=0)
            for nama, nilai in zip(NAMES, f1):
                baris.append({"model": model, "skenario": skenario, "kelas": nama, "f1": nilai})
    return pd.DataFrame(baris)


def gambar_f1_per_kelas(f1):
    bagian = f1[f1["skenario"] == "S2"]
    y = np.arange(len(NAMES))
    tinggi = 0.38
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, model in enumerate(WARNA):
        nilai = bagian[bagian["model"] == model].set_index("kelas").loc[NAMES, "f1"].values
        ax.barh(y + (i - 0.5) * tinggi, nilai, tinggi, label=model, color=WARNA[model])
    ax.set_yticks(y, NAMES, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 pada data uji")
    ax.set_title("F1 per kelas, S2 (32 fitur), split fold", fontsize=11)
    ax.grid(axis="x", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "f1_per_kelas.png", dpi=150)
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)

    df = muat_hasil()
    df.to_csv(REPORTS / "perbandingan.csv", index=False)
    gambar_perbandingan(df)

    bocor = hitung_kebocoran(df)
    bocor.to_csv(REPORTS / "kebocoran.csv", index=False)
    gambar_kebocoran(bocor)

    f1 = hitung_f1_per_kelas()
    f1.to_csv(REPORTS / "f1_per_kelas.csv", index=False)
    gambar_f1_per_kelas(f1)

    pd.set_option("display.width", 120)
    print("Perbandingan pada data uji:")
    print(df.to_string(index=False, float_format="%.3f"))
    print("\nSelisih split acak - split fold:")
    print(bocor.to_string(index=False, float_format="%+.3f"))
    print("\nTersimpan di", REPORTS)


if __name__ == "__main__":
    main()
