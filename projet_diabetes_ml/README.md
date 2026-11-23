# Projet ML — Prédiction du diabète (Pima Indians Diabetes)

Classification binaire : prédire si une patiente est diabétique (`Outcome` = 1) à partir de
8 mesures médicales (768 patientes).

## Structure du projet

```
projet_diabetes_ml/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/diabetes.csv            # données brutes (jamais modifiées)
│   └── processed/                  # train.csv / test.csv (créés par le notebook 02)
├── notebooks/
│   ├── 01_exploration_donnees.ipynb          # EDA
│   ├── 02_nettoyage_preprocessing.ipynb      # nettoyage + split + pipeline
│   ├── 03_entrainement_cross_validation.ipynb# CV, comparaison, GridSearch, sauvegarde
│   ├── 04_evaluation_modele.ipynb            # métriques, matrice de confusion, ROC, erreurs
│   └── 05_prediction_nouveau_patient.ipynb   # utilisation du modèle
├── src/
│   ├── config.py                   # chemins et constantes
│   ├── data.py                     # chargement, nettoyage, split
│   ├── preprocessing.py            # pipeline imputation + scaling
│   ├── models.py                   # modèles candidats + grille
│   ├── evaluate.py                 # métriques et graphiques
│   └── train.py                    # entraînement complet en une commande
├── models/                         # best_model.joblib
└── reports/
    ├── figures/                    # graphiques PNG
    └── metrics/                    # cv_results.csv, test_metrics.json
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows : .venv\Scripts\activate
pip install -r requirements.txt
```

## Utilisation

**Option A — notebooks** (dans l'ordre) : `jupyter notebook`, puis ouvrir `notebooks/01...` à `05...`.
Les notebooks 02, 03 et 04 dépendent des fichiers produits par le précédent.

**Option B — une seule commande** depuis la racine du projet :

```bash
python -m src.train
```

## Méthodologie

1. **Nettoyage** : les 0 impossibles (Glucose, BloodPressure, SkinThickness, Insulin, BMI) deviennent des `NaN`.
2. **Split** stratifié 80 / 20 (`random_state=42`), fait *avant* tout prétraitement.
3. **Pipeline** : imputation par la médiane -> standardisation -> modèle (appris sur le train uniquement).
4. **Validation croisée** stratifiée à 5 plis sur 4 modèles (Régression logistique, KNN, SVM, Random Forest).
5. **GridSearchCV** sur le Random Forest (critère : ROC-AUC).
6. **Évaluation** sur le test : accuracy, precision, recall, F1, ROC-AUC, matrice de confusion.

## Résultats (jeu de test, Random Forest)

| Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| 0.734 | 0.651 | 0.519 | 0.577 | 0.812 |

Limite principale : un recall d'environ 52 %, donc beaucoup de diabétiques non détectés
(26 faux négatifs sur 54). Le notebook 04 étudie l'effet d'un seuil de décision plus bas.
Le jeu de test est petit (154 lignes) : les écarts entre modèles sont à interpréter avec prudence.

## Pistes d'amélioration

- Gérer le déséquilibre (`class_weight="balanced"`, SMOTE)
- Tester XGBoost / LightGBM
- Optimiser le seuil de décision ou le critère sur le recall
- Imputation plus fine (KNNImputer, IterativeImputer)
