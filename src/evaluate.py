"""Fungsi evaluasi bersama, dipakai oleh Gaussian NB dan K-NN."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             mean_absolute_error, mean_squared_error,
                             precision_recall_fscore_support)

from config import CLASS_NAMES

LABELS = sorted(CLASS_NAMES)                    # [0, 1, ..., 9]
NAMES = [CLASS_NAMES[i] for i in LABELS]        # nama kelas, urut sama dengan LABELS


def hitung_metrik(y_true, y_pred):
    """Akurasi, precision/recall/F1 (macro), dan MAE/MSE pada ID kelas."""
    p, r, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0)
    return {
        "akurasi": accuracy_score(y_true, y_pred),
        "precision_macro": p,
        "recall_macro": r,
        "f1_macro": f1,
        # Kelas suara tidak berurutan, jadi MAE dan MSE pada ID kelas
        # hanya pelengkap dan tidak dipakai untuk menarik kesimpulan.
        "mae_id_kelas": mean_absolute_error(y_true, y_pred),
        "mse_id_kelas": mean_squared_error(y_true, y_pred),
    }


def laporan_per_kelas(y_true, y_pred):
    """Teks tabel precision, recall, dan F1 untuk tiap kelas."""
    return classification_report(y_true, y_pred, labels=LABELS,
                                 target_names=NAMES, zero_division=0)


def gambar_confusion(y_true, y_pred, judul, path):
    """Simpan gambar confusion matrix ke path, kembalikan matriksnya."""
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(NAMES)), NAMES, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(NAMES)), NAMES, fontsize=8)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Sebenarnya")
    ax.set_title(judul, fontsize=10)
    batas = cm.max() / 2 if cm.max() else 1
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                    color="white" if cm[i, j] > batas else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return cm