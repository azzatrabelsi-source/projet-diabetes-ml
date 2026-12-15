
"""Définition des modèles candidats et de leurs grilles d'hyperparamètres."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from src.config import RANDOM_STATE
from src.preprocessing import build_pipeline


def get_models() -> dict:
    """Retourne les quatre modèles candidats dans leurs pipelines."""
    return {
        "Logistic Regression": build_pipeline(
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
        ),
        "KNN": build_pipeline(
            KNeighborsClassifier()
        ),
        "SVM (RBF)": build_pipeline(
            SVC(probability=True, random_state=RANDOM_STATE)
        ),
        "Random Forest": build_pipeline(
            RandomForestClassifier(random_state=RANDOM_STATE)
        ),
    }


def get_model_search_spaces() -> dict:
    """Retourne les pipelines et les grilles de recherche des quatre modèles."""

    return {
        "Logistic Regression": {
            "pipeline": build_pipeline(
                LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
            ),
            "params": {
                "model__C": [0.1, 1, 10],
                "model__class_weight": [None, "balanced"],
            },
        },

        "KNN": {
            "pipeline": build_pipeline(KNeighborsClassifier()),
            "params": {
                "model__n_neighbors": [5, 7, 9],
                "model__weights": ["uniform", "distance"],
            },
        },

        "SVM (RBF)": {
            "pipeline": build_pipeline(
                SVC(probability=True, random_state=RANDOM_STATE)
            ),
            "params": {
                "model__C": [0.5, 1, 2],
                "model__gamma": ["scale", "auto"],
                "model__class_weight": [None, "balanced"],
            },
        },

        "Random Forest": {
            "pipeline": build_pipeline(
                RandomForestClassifier(random_state=RANDOM_STATE)
            ),
            "params": {
                "model__n_estimators": [200, 400],
                "model__max_depth": [None, 5, 10],
                "model__min_samples_leaf": [1, 3],
                "model__class_weight": [None, "balanced"],
            },
        },
    }


# Fonctions conservées pour assurer la compatibilité
# avec les anciens notebooks et scripts.

def get_rf_pipeline():
    """Retourne un pipeline Random Forest."""
    return build_pipeline(
        RandomForestClassifier(random_state=RANDOM_STATE)
    )


def get_rf_param_grid() -> dict:
    """Retourne la grille historique du Random Forest."""
    return {
        "model__n_estimators": [200, 400],
        "model__max_depth": [None, 5, 10],
        "model__min_samples_leaf": [1, 3, 5],
    }
