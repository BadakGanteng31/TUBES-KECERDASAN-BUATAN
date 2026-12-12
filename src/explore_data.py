"""Eksplorasi metadata UrbanSound8K: jumlah klip per kelas dan per fold."""
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import DATA_RAW, REPORTS, FIGURES


def main():
    meta = pd.read_csv(DATA_RAW / "metadata" / "UrbanSound8K.csv")
    print("Jumlah klip :", len(meta))
    print("Jumlah kelas:", meta["class"].nunique())

    # Tabel jumlah klip: baris = kelas, kolom = fold
    tabel = pd.crosstab(meta["class"], meta["fold"])
    print(tabel)

    REPORTS.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    tabel.to_csv(REPORTS / "distribusi_kelas_per_fold.csv")

    # Grafik jumlah klip per kelas
    jumlah = meta["class"].value_counts().sort_values()
    ax = jumlah.plot.barh(figsize=(7, 4), color="#4c78a8")
    ax.set_xlabel("Jumlah klip")
    ax.set_title("Distribusi kelas UrbanSound8K")
    ax.figure.tight_layout()
    ax.figure.savefig(FIGURES / "distribusi_kelas.png", dpi=150)
    print("Tersimpan di", REPORTS)


if __name__ == "__main__":
    main()