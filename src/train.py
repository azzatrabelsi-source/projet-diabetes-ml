"""Entraînement et comparaison des modèles de Machine Learning.

Usage depuis la racine du projet :
    python -m src.train
"""

import json

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold

from src.config import (
    CV_FOLDS,
    METRICS_DIR,
    MODEL_PATH,
    MODELS_DIR,
    RANDOM_STATE,
)
from src.data import (
    load_raw_data,
    replace_invalid_zeros,
    save_processed,
    split_train_test,
)
from src.evaluate import compute_metrics
from src.models import get_model_search_spaces


def main():

    # 1. Chargement et préparation des données
    print("=" * 60)
    print("ÉTAPE 1 : PRÉPARATION DES DONNÉES")
    print("=" * 60)

    df = replace_invalid_zeros(load_raw_data())

    X_train, X_test, y_train, y_test = split_train_test(df)

    save_processed(X_train, X_test, y_train, y_test)

    print(f"Train : {X_train.shape}")
    print(f"Test  : {X_test.shape}")

    # 2. Configuration de la validation croisée
    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    # 3. Optimisation des quatre modèles
    print("\n" + "=" * 60)
    print("ÉTAPE 2 : OPTIMISATION DES MODÈLES")
    print("=" * 60)

    search_spaces = get_model_search_spaces()

    results = []
    best_search = None
    best_model_name = None
    best_score = -1

    for name, space in search_spaces.items():

        print(f"\nRecherche pour : {name}")

        grid = GridSearchCV(
            estimator=space["pipeline"],
            param_grid=space["params"],
            scoring=scoring,
            refit="roc_auc",
            cv=cv,
            n_jobs=-1,
            return_train_score=False,
        )

        grid.fit(X_train, y_train)

        index = grid.best_index_
        cv_results = grid.cv_results_

        row = {
            "modele": name,
            "accuracy": cv_results["mean_test_accuracy"][index],
            "precision": cv_results["mean_test_precision"][index],
            "recall": cv_results["mean_test_recall"][index],
            "f1": cv_results["mean_test_f1"][index],
            "roc_auc": cv_results["mean_test_roc_auc"][index],
            "roc_auc_std": cv_results["std_test_roc_auc"][index],
            "best_params": str(grid.best_params_),
        }

        results.append(row)

        print(f"Meilleur ROC-AUC CV : {grid.best_score_:.3f}")
        print(f"Meilleurs paramètres : {grid.best_params_}")

        if grid.best_score_ > best_score:
            best_score = grid.best_score_
            best_search = grid
            best_model_name = name

    # 4. Comparaison des modèles optimisés
    df_cv = pd.DataFrame(results)

    df_cv = df_cv.sort_values(
        by="roc_auc",
        ascending=False,
    ).reset_index(drop=True)

    print("\n" + "=" * 60)
    print("ÉTAPE 3 : COMPARAISON FINALE")
    print("=" * 60)

    print(
        df_cv.drop(columns=["best_params"])
        .round(3)
        .to_string(index=False)
    )

    print(f"\nModèle sélectionné : {best_model_name}")
    print(f"ROC-AUC en validation croisée : {best_score:.3f}")

    # 5. Évaluation finale sur le jeu de test indépendant
    print("\n" + "=" * 60)
    print("ÉTAPE 4 : ÉVALUATION SUR LE TEST")
    print("=" * 60)

    best_model = best_search.best_estimator_

    y_pred = best_model.predict(X_test)
    y_proba = best_model.predict_proba(X_test)[:, 1]

    test_metrics = compute_metrics(
        y_test,
        y_pred,
        y_proba,
    )

    for metric, value in test_metrics.items():
        print(f"{metric:12s} : {value:.3f}")

    # 6. Sauvegarde du modèle et des résultats
    print("\n" + "=" * 60)
    print("ÉTAPE 5 : SAUVEGARDE")
    print("=" * 60)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(best_model, MODEL_PATH)

    df_cv.to_csv(
        METRICS_DIR / "cv_results.csv",
        index=False,
    )

    final_results = {
        "selected_model": best_model_name,
        "best_cv_roc_auc": float(best_score),
        "best_params": best_search.best_params_,
        "test_metrics": {
            key: float(value)
            for key, value in test_metrics.items()
        },
    }

    (METRICS_DIR / "test_metrics.json").write_text(
        json.dumps(
            final_results,
            indent=2,
            ensure_ascii=False,
            default=str,
        ),
        encoding="utf-8",
    )

    print(f"Modèle sauvegardé : {MODEL_PATH}")
    print(f"Résultats sauvegardés dans : {METRICS_DIR}")

    print("\nEntraînement terminé !")


if __name__ == "__main__":
    main()