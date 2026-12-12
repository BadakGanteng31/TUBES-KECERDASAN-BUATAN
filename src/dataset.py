"""Memuat features.csv dan memilih kolom fitur."""
import pandas as pd

from config import FEATURES_CSV

META = {"slice_file_name", "fold", "classID", "class"}   # kolom bukan fitur


def muat_fitur():
    """Baca features.csv. Baris yang punya nilai kosong dibuang."""
    df = pd.read_csv(FEATURES_CSV)
    n_kosong = int(df.isna().any(axis=1).sum())
    if n_kosong:
        print(f"Peringatan: {n_kosong} baris punya nilai kosong dan dibuang.")
        df = df.dropna()
    return df


def pilih_kolom(df, himpunan):
    """Nama kolom fitur. himpunan: 'mfcc' (26 fitur) atau 'semua' (32 fitur)."""
    kolom = [c for c in df.columns if c not in META]
    if himpunan == "mfcc":
        kolom = [c for c in kolom if c.startswith("mfcc")]
    return kolom