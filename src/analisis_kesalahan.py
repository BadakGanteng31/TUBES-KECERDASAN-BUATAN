"""Analisis kesalahan: kenapa pasangan kelas tertentu sering tertukar?

Langkah:
    1. Baca prediksi data uji dari satu skenario (hasil gaussian_nb.py atau model lain).
    2. Cari pasangan kelas yang paling sering tertukar (dua arah: A->B ditambah B->A).
    3. Untuk tiap pasangan, bandingkan fitur kedua kelas.
       Ukuran bedanya: d = |rata-rata A - rata-rata B| / simpangan baku gabungan.
       d kecil (< 0,5) berarti sebaran fitur kedua kelas banyak yang tumpang tindih,
       sehingga model sulit membedakannya.

Contoh:
    python src/analisis_kesalahan.py --prediksi reports/prediksi_gnb_S1_fold.csv --nama gnb_S1_fold
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import REPORTS, FIGURES, CLASS_NAMES
from dataset import muat_fitur

# Fitur yang mudah dijelaskan secara fisik
FITUR = ["centroid_mean", "zcr_mean", "rms_mean", "rms_std", "centroid_std", "mfcc1_mean"]
FITUR_GAMBAR = ["centroid_mean", "zcr_mean", "rms_mean", "rms_std"]


def pasangan_teratas(pred, n):
    """n pasangan kelas tak berarah dengan jumlah salah tukar terbanyak."""
    salah = pred[pred["classID"] != pred["prediksi"]]
    hitung = {}
    for a, b in zip(salah["classID"], salah["prediksi"]):
        kunci = tuple(sorted((int(a), int(b))))
        hitung[kunci] = hitung.get(kunci, 0) + 1
    return sorted(hitung.items(), key=lambda kv: -kv[1])[:n]


def cohen_d(x, y):
    """Selisih rata-rata dibagi simpangan baku gabungan (ukuran tumpang tindih)."""
    sp = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
    return abs(x.mean() - y.mean()) / sp if sp > 0 else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prediksi", type=Path, required=True, help="CSV prediksi data uji")
    ap.add_argument("--nama", required=True, help="nama untuk file keluaran, mis. gnb_S1_fold")
    ap.add_argument("--top", type=int, default=5, help="jumlah pasangan teratas")
    args = ap.parse_args()

    df = muat_fitur()
    pred = pd.read_csv(args.prediksi)
    pasangan = pasangan_teratas(pred, args.top)

    baris, teks = [], [f"ANALISIS KESALAHAN: {args.nama}\n",
                       f"Data uji: {len(pred)} klip, salah: {int((pred['classID'] != pred['prediksi']).sum())}\n",
                       "Pasangan kelas paling sering tertukar:"]
    for (a, b), n in pasangan:
        teks.append(f"  {CLASS_NAMES[a]} <-> {CLASS_NAMES[b]}: {n} kesalahan")
    teks.append("\nPerbandingan fitur per pasangan (seluruh klip).")
    teks.append("d = selisih rata-rata / simpangan baku gabungan; d < 0,5 = banyak tumpang tindih.\n")

    for (a, b), _ in pasangan:
        da, db = df[df["classID"] == a], df[df["classID"] == b]
        teks.append(f"{CLASS_NAMES[a]} vs {CLASS_NAMES[b]}")
        for f in FITUR:
            d = cohen_d(da[f], db[f])
            baris.append({"kelas_a": CLASS_NAMES[a], "kelas_b": CLASS_NAMES[b], "fitur": f,
                          "rata2_a": da[f].mean(), "rata2_b": db[f].mean(), "d": d})
            teks.append(f"  {f:14s} {da[f].mean():9.3f} vs {db[f].mean():9.3f}   d = {d:.2f}")
        teks.append("")

    REPORTS.mkdir(exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(baris).to_csv(REPORTS / f"analisis_kesalahan_{args.nama}.csv", index=False)
    (REPORTS / f"analisis_kesalahan_{args.nama}.txt").write_text("\n".join(teks), encoding="utf-8")
    print("\n".join(teks))

    # Gambar: boxplot 4 fitur untuk tiap pasangan
    fig, axes = plt.subplots(len(pasangan), len(FITUR_GAMBAR), figsize=(11, 2.3 * len(pasangan)))
    for i, ((a, b), _) in enumerate(pasangan):
        for j, f in enumerate(FITUR_GAMBAR):
            ax = axes[i, j]
            ax.boxplot([df.loc[df["classID"] == a, f], df.loc[df["classID"] == b, f]],
                       showfliers=False)
            ax.set_xticks([1, 2], [CLASS_NAMES[a], CLASS_NAMES[b]], fontsize=6, rotation=15)
            ax.tick_params(axis="y", labelsize=7)
            if i == 0:
                ax.set_title(f, fontsize=9)
    fig.suptitle(f"Sebaran fitur pada pasangan kelas yang sering tertukar ({args.nama})", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES / f"analisis_kesalahan_{args.nama}.png", dpi=150)
    plt.close(fig)
    print(f"Tersimpan di {REPORTS}")


if __name__ == "__main__":
    main()