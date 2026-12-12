"""Dua cara membagi data: per fold (utama) dan acak (pembanding)."""
from sklearn.model_selection import train_test_split

from config import (TRAIN_FOLDS, VAL_FOLDS, TEST_FOLDS,
                    RANDOM_TEST_SIZE, RANDOM_VAL_SIZE, RANDOM_STATE)


def split_by_fold(df):
    """Per fold bawaan dataset: latih fold 1-7, validasi fold 10, uji fold 8-9.
    Klip dari rekaman yang sama selalu berada dalam fold yang sama,
    jadi data uji benar-benar berasal dari rekaman yang belum pernah dilihat model."""
    train = df[df["fold"].isin(TRAIN_FOLDS)]
    val = df[df["fold"].isin(VAL_FOLDS)]
    test = df[df["fold"].isin(TEST_FOLDS)]
    return train, val, test


def split_random(df):
    """Acak (stratified): 70% latih, 10% validasi, 20% uji.
    Fold bawaan diabaikan, jadi potongan dari rekaman yang sama bisa
    tersebar ke latih dan uji (sumber kebocoran data)."""
    train_val, test = train_test_split(
        df, test_size=RANDOM_TEST_SIZE,
        stratify=df["classID"], random_state=RANDOM_STATE)
    # validasi = 10% dari total = 0,10 / 0,80 = 12,5% dari sisa setelah uji diambil
    val_size = RANDOM_VAL_SIZE / (1 - RANDOM_TEST_SIZE)
    train, val = train_test_split(
        train_val, test_size=val_size,
        stratify=train_val["classID"], random_state=RANDOM_STATE)
    return train, val, test


SPLITS = {"fold": split_by_fold, "acak": split_random}