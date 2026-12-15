"""Tests du pipeline de prétraitement."""

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.preprocessing import build_pipeline


def test_build_pipeline():
    """Vérifie la structure du pipeline."""

    model = LogisticRegression(max_iter=1000)
    pipeline = build_pipeline(model)

    assert isinstance(pipeline, Pipeline)

    assert list(pipeline.named_steps.keys()) == [
        "imputer",
        "scaler",
        "model",
    ]


def test_pipeline_fit_predict():
    """Vérifie l'entraînement et les prédictions."""

    X = pd.DataFrame({
        "Glucose": [100, 120, 140, 160, 110, 130],
        "BMI": [25, 30, 35, 40, 28, 32],
    })

    y = pd.Series([0, 0, 1, 1, 0, 1])

    # Ajout d'une valeur manquante.
    X.loc[0, "BMI"] = np.nan

    pipeline = build_pipeline(
        LogisticRegression(max_iter=1000)
    )

    pipeline.fit(X, y)

    predictions = pipeline.predict(X)

    assert len(predictions) == len(y)
    assert set(predictions).issubset({0, 1})
    assert not np.isnan(predictions).any()