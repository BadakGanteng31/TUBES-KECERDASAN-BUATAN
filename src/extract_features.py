"""Ekstraksi fitur seluruh klip -> data/processed/features.csv

Contoh:
    python src/extract_features.py                      # seluruh dataset (lama)
    python src/extract_features.py --max-per-fold 5     # uji cepat (50 klip)

Boleh dihentikan (Ctrl+C) lalu dijalankan lagi: klip yang sudah selesai dilewati.
"""
import argparse

import pandas as pd

from config import DATA_RAW, FEATURES_CSV, RANDOM_STATE
from features import extract_features

META_COLS = ["slice_file_name", "fold", "classID", "class"]


def simpan(lama, baris, path):
    """Gabungkan hasil lama dan hasil baru, tulis ke CSV."""
    baru = pd.DataFrame(baris)
    pd.concat([lama, baru], ignore_index=True).to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-fold", type=int, default=None,
                    help="ambil paling banyak N klip acak per fold (untuk uji cepat)")
    args = ap.parse_args()

    meta = pd.read_csv(DATA_RAW / "metadata" / "UrbanSound8K.csv")
    if args.max_per_fold:
        meta = pd.concat([g.sample(min(len(g), args.max_per_fold), random_state=RANDOM_STATE)
                          for _, g in meta.groupby("fold")])
        print(f"Mode uji cepat: {len(meta)} klip")

    # Resume: lewati klip yang sudah ada di CSV
    lama = pd.DataFrame()
    if FEATURES_CSV.exists():
        lama = pd.read_csv(FEATURES_CSV)
        meta = meta[~meta["slice_file_name"].isin(lama["slice_file_name"])]
        print(f"Resume: {len(lama)} klip sudah ada, sisa {len(meta)}")

    FEATURES_CSV.parent.mkdir(parents=True, exist_ok=True)
    baris, gagal = [], []
    total = len(meta)
    for n, (_, r) in enumerate(meta.iterrows(), start=1):
        path = DATA_RAW / "audio" / f"fold{r['fold']}" / r["slice_file_name"]
        try:
            fitur = extract_features(path)
        except Exception as e:              # file rusak atau tidak terbaca
            gagal.append((r["slice_file_name"], str(e)))
            continue
        baris.append({**{c: r[c] for c in META_COLS}, **fitur})
        if n % 200 == 0:
            print(f"  {n}/{total} klip diproses")
            simpan(lama, baris, FEATURES_CSV)

    simpan(lama, baris, FEATURES_CSV)
    hasil = pd.read_csv(FEATURES_CSV)
    print(f"Selesai. {len(hasil)} klip tersimpan di {FEATURES_CSV}")
    if gagal:
        print(f"{len(gagal)} klip gagal dibaca:")
        for nama, err in gagal[:10]:
            print(f"  - {nama}: {err}")


if __name__ == "__main__":
    main()