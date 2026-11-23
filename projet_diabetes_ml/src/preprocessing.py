"""Pipeline de prétraitement : imputation + standardisation + modèle."""
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_pipeline(model, imputer_strategy: str = "median") -> Pipeline:
    """Enchaîne imputation -> scaling -> modèle.

    Le pipeline est ajusté uniquement sur le train, ce qui évite
    toute fuite de données (data leakage) vers le test.
    """
    return Pipeline([
        ("imputer", SimpleImputer(strategy=imputer_strategy)),
        ("scaler", StandardScaler()),
        ("model", model),
    ])
