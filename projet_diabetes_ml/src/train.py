"""Entraînement de bout en bout en ligne de commande.

Usage (depuis la racine du projet) :
    python -m src.train
"""
import json

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate

from src.config import CV_FOLDS, METRICS_DIR, MODEL_PATH, MODELS_DIR, RANDOM_STATE
from src.data import (load_raw_data, replace_invalid_zeros, save_processed,
                      split_train_test)
from src.evaluate import compute_metrics
from src.models import get_models, get_rf_param_grid, get_rf_pipeline


def main():
    # 1. Données
    df = replace_invalid_zeros(load_raw_data())
    X_train, X_test, y_train, y_test = split_train_test(df)
    save_processed(X_train, X_test, y_train, y_test)
    print(f"Train : {X_train.shape} | Test : {X_test.shape}")

    # 2. Validation croisée de tous les modèles
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, pipe in get_models().items():
        s = cross_validate(pipe, X_train, y_train, cv=cv,
                           scoring=["accuracy", "precision", "recall", "f1", "roc_auc"])
        rows.append({"modele": name,
                     **{k: s[f"test_{k}"].mean()
                        for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]}})
    df_cv = pd.DataFrame(rows).set_index("modele").round(3)
    print("\nValidation croisée :\n", df_cv)

    # 3. GridSearch du Random Forest
    grid = GridSearchCV(get_rf_pipeline(), get_rf_param_grid(),
                        cv=cv, scoring="roc_auc", n_jobs=-1)
    grid.fit(X_train, y_train)
    print("\nMeilleurs paramètres :", grid.best_params_)

    # 4. Évaluation sur le test
    best = grid.best_estimator_
    y_pred = best.predict(X_test)
    y_proba = best.predict_proba(X_test)[:, 1]
    metrics = compute_metrics(y_test, y_pred, y_proba)
    print("\nMétriques test :", {k: round(v, 3) for k, v in metrics.items()})

    # 5. Sauvegardes
    MODELS_DIR.mkdir(exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, MODEL_PATH)
    df_cv.to_csv(METRICS_DIR / "cv_results.csv")
    (METRICS_DIR / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"\nModèle sauvegardé : {MODEL_PATH}")


if __name__ == "__main__":
    main()
