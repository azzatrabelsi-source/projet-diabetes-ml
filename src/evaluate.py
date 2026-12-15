"""Évaluation du modèle et génération des graphiques."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import FIGURES_DIR


def compute_metrics(y_true, y_pred, y_proba=None) -> dict:
    """Calcule les métriques de classification binaire."""

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }

    if y_proba is not None:
        metrics["roc_auc"] = roc_auc_score(y_true, y_proba)

    return metrics


def save_fig(fig, name: str) -> None:
    """Enregistre une figure dans reports/figures/."""

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    cm,
    labels=("Non diabétique", "Diabétique"),
    title=None,
):
    """Trace la matrice de confusion."""

    fig, ax = plt.subplots(figsize=(6, 5))

    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=list(labels),
    ).plot(
        ax=ax,
        cmap="Blues",
        colorbar=False,
    )

    ax.set_title(title or "Matrice de confusion")
    fig.tight_layout()

    return fig


def plot_roc(y_true, y_proba, label="Modèle"):
    """Trace la courbe ROC."""

    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)

    fig, ax = plt.subplots(figsize=(6, 5))

    ax.plot(
        fpr,
        tpr,
        label=f"{label} (AUC = {auc:.3f})",
    )

    ax.plot([0, 1], [0, 1], "k--", label="Hasard")

    ax.set_xlabel("Taux de faux positifs")
    ax.set_ylabel("Taux de vrais positifs (Recall)")
    ax.set_title("Courbe ROC")
    ax.legend()
    fig.tight_layout()

    return fig


def plot_precision_recall(y_true, y_proba):
    """Trace la courbe Precision-Recall."""

    precision, recall, _ = precision_recall_curve(
        y_true,
        y_proba,
    )

    average_precision = average_precision_score(
        y_true,
        y_proba,
    )

    fig, ax = plt.subplots(figsize=(6, 5))

    ax.plot(
        recall,
        precision,
        label=f"Average Precision = {average_precision:.3f}",
    )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Courbe Precision-Recall")
    ax.legend()
    fig.tight_layout()

    return fig


def plot_feature_importance(model, feature_names):
    """Affiche l'importance des variables du modèle."""

    estimator = model.named_steps["model"]

    if hasattr(estimator, "feature_importances_"):
        importance = estimator.feature_importances_
        title = "Importance des variables - Random Forest"

    elif hasattr(estimator, "coef_"):
        importance = np.abs(estimator.coef_[0])
        title = "Importance absolue des coefficients - Logistic Regression"

    else:
        print(
            "Importance des variables indisponible "
            "pour ce type de modèle."
        )
        return None

    indices = np.argsort(importance)

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.barh(
        np.array(feature_names)[indices],
        importance[indices],
    )

    ax.set_xlabel("Importance")
    ax.set_title(title)
    fig.tight_layout()

    return fig


if __name__ == "__main__":

    import joblib

    from src.config import MODEL_PATH
    from src.data import load_processed

    print("Chargement du modèle et des données...")

    model = joblib.load(MODEL_PATH)

    X_train, X_test, y_train, y_test = load_processed()

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    # 1. Matrice de confusion
    cm = confusion_matrix(y_test, y_pred)

    save_fig(
        plot_confusion_matrix(cm),
        "confusion_matrix.png",
    )

    # 2. Courbe ROC
    save_fig(
        plot_roc(y_test, y_proba),
        "roc_curve.png",
    )

    # 3. Courbe Precision-Recall
    save_fig(
        plot_precision_recall(y_test, y_proba),
        "precision_recall_curve.png",
    )

    # 4. Importance des variables
    fig = plot_feature_importance(model, X_train.columns)

    if fig is not None:
        save_fig(fig, "feature_importance.png")

    print("\nÉvaluation terminée !")
    print(f"Graphiques enregistrés dans : {FIGURES_DIR}")