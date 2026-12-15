"""Tests du chargement et du nettoyage des données."""

import numpy as np
import pandas as pd

from src.data import (
    load_raw_data,
    replace_invalid_zeros,
    split_features_target,
)


def test_load_raw_data():
    """Vérifie le chargement du dataset original."""

    df = load_raw_data()

    assert isinstance(df, pd.DataFrame)
    assert df.shape == (768, 9)
    assert "Outcome" in df.columns


def test_replace_invalid_zeros():
    """Vérifie le remplacement des zéros invalides."""

    df = pd.DataFrame({
        "Glucose": [100, 0, 120],
        "BloodPressure": [70, 0, 80],
        "SkinThickness": [20, 0, 25],
        "Insulin": [80, 0, 100],
        "BMI": [25, 0, 30],
        "Outcome": [0, 1, 0],
    })

    cleaned = replace_invalid_zeros(df)

    columns = [
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
    ]

    for column in columns:
        assert pd.isna(cleaned.loc[1, column])

    # Vérifie que le DataFrame original reste inchangé.
    assert df.loc[1, "Glucose"] == 0


def test_split_features_target():
    """Vérifie la séparation entre X et y."""

    df = pd.DataFrame({
        "Glucose": [100, 120, 140],
        "BMI": [25, 30, 35],
        "Outcome": [0, 1, 1],
    })

    X, y = split_features_target(df)

    assert "Outcome" not in X.columns
    assert len(X) == len(y)
    assert y.tolist() == [0, 1, 1]