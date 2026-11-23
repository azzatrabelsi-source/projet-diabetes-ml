"""Fonctions d'évaluation : métriques et graphiques."""
import matplotlib.pyplot as plt
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)

from src.config import FIGURES_DIR


def compute_metrics(y_true, y_pred, y_proba=None) -> dict:
    """Calcule les métriques de classification binaire."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
    }
    if y_proba is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
    return metrics


def save_fig(fig, name: str) -> None:
    """Enregistre une figure dans reports/figures/."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / name, dpi=120, bbox_inches="tight")


def plot_confusion_matrix(cm, labels=("Non diabétique", "Diabétique"), title=None):
    """Trace une matrice de confusion déjà calculée."""
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(cm, display_labels=list(labels)).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title or "Matrice de confusion")
    fig.tight_layout()
    return fig


def plot_roc(y_true, y_proba, label="Modèle"):
    """Trace la courbe ROC."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"{label} (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", label="Hasard")
    ax.set_xlabel("Taux de faux positifs")
    ax.set_ylabel("Taux de vrais positifs (Recall)")
    ax.set_title("Courbe ROC")
    ax.legend()
    fig.tight_layout()
    return fig
