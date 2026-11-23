"""Définition des modèles candidats et de la grille d'hyperparamètres."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from src.config import RANDOM_STATE
from src.preprocessing import build_pipeline


def get_models() -> dict:
    """Retourne les 4 modèles candidats (chacun dans son pipeline)."""
    return {
        "Logistic Regression": build_pipeline(
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        "KNN": build_pipeline(KNeighborsClassifier(n_neighbors=7)),
        "SVM (RBF)": build_pipeline(
            SVC(probability=True, random_state=RANDOM_STATE)),
        "Random Forest": build_pipeline(
            RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE)),
    }


def get_rf_pipeline():
    """Pipeline Random Forest de base (pour le GridSearch)."""
    return build_pipeline(RandomForestClassifier(random_state=RANDOM_STATE))


def get_rf_param_grid() -> dict:
    """Grille d'hyperparamètres du Random Forest."""
    return {
        "model__n_estimators": [200, 400],
        "model__max_depth": [None, 5, 10],
        "model__min_samples_leaf": [1, 3, 5],
    }
