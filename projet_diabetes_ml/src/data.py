"""Chargement, nettoyage et découpage des données."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (DATA_RAW, DATA_PROCESSED, TARGET, COLS_ZERO_INVALIDE,
                        RANDOM_STATE, TEST_SIZE)


def load_raw_data(path=DATA_RAW) -> pd.DataFrame:
    """Lit le CSV brut."""
    return pd.read_csv(path)


def replace_invalid_zeros(df: pd.DataFrame, cols=COLS_ZERO_INVALIDE) -> pd.DataFrame:
    """Remplace les 0 impossibles (glucose, tension, ...) par NaN."""
    df = df.copy()
    df[cols] = df[cols].replace(0, np.nan)
    return df


def split_features_target(df: pd.DataFrame):
    """Sépare X (variables) et y (cible)."""
    return df.drop(columns=TARGET), df[TARGET]


def split_train_test(df: pd.DataFrame):
    """Split stratifié 80/20 -> X_train, X_test, y_train, y_test."""
    X, y = split_features_target(df)
    return train_test_split(X, y, test_size=TEST_SIZE,
                            random_state=RANDOM_STATE, stratify=y)


def save_processed(X_train, X_test, y_train, y_test) -> None:
    """Sauvegarde train.csv et test.csv dans data/processed/."""
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
    X_train.assign(**{TARGET: y_train}).to_csv(DATA_PROCESSED / "train.csv", index=False)
    X_test.assign(**{TARGET: y_test}).to_csv(DATA_PROCESSED / "test.csv", index=False)


def load_processed():
    """Recharge X_train, X_test, y_train, y_test depuis data/processed/."""
    train = pd.read_csv(DATA_PROCESSED / "train.csv")
    test = pd.read_csv(DATA_PROCESSED / "test.csv")
    X_train, y_train = split_features_target(train)
    X_test, y_test = split_features_target(test)
    return X_train, X_test, y_train, y_test
