# Diabetes Prediction using Machine Learning

An end-to-end Machine Learning project for diabetes risk prediction using the Pima Indians Diabetes dataset.

## Project Overview

This project explores and compares several Machine Learning algorithms to predict diabetes. It covers the complete ML workflow, from data exploration and preprocessing to model optimization, evaluation, and deployment through a Streamlit web application.

**Disclaimer:** This project is developed for educational and academic purposes only. It is not a clinically validated diagnostic tool and must not be used to make medical decisions.

## Dataset

The project uses the Pima Indians Diabetes dataset:

- 768 observations
- 8 input features
- 1 target variable: `Outcome`

### Features

- Pregnancies
- Glucose
- BloodPressure
- SkinThickness
- Insulin
- BMI
- DiabetesPedigreeFunction
- Age

Target variable:

- `0`: No diabetes
- `1`: Diabetes

Zero values in Glucose, BloodPressure, SkinThickness, Insulin, and BMI are treated as missing values during preprocessing.

## Machine Learning Workflow

1. Data loading and exploration
2. Exploratory Data Analysis (EDA)
3. Data cleaning and preprocessing
4. Stratified train/test split
5. Machine Learning model training
6. Hyperparameter optimization using GridSearchCV
7. Model comparison using stratified 5-fold cross-validation
8. Final evaluation on the test set
9. Model serialization
10. Interactive prediction using Streamlit

The preprocessing pipeline includes median imputation and feature standardization. It is integrated with the estimator to avoid data leakage during cross-validation.

## Models Evaluated

Four algorithms were compared:

- Logistic Regression
- Random Forest
- Support Vector Machine (SVM with RBF kernel)
- K-Nearest Neighbors (KNN)

**Selected model: Logistic Regression**

The model was selected based on its highest cross-validation ROC-AUC score.

## Model Performance

### Cross-validation results

| Model | ROC-AUC |
|---|---:|
| Logistic Regression | 0.845 |
| Random Forest | 0.839 |
| SVM (RBF) | 0.838 |
| KNN | 0.817 |

### Final test results

| Metric | Score |
|---|---:|
| Accuracy | 0.708 |
| Precision | 0.571 |
| Recall | 0.667 |
| F1-score | 0.615 |
| ROC-AUC | 0.810 |

These results indicate that the model has predictive potential, but its performance is not sufficient for clinical use.

## Visual Results

The project includes visualizations for:

- Target distribution
- Feature distributions and boxplots
- Feature relationships and correlation matrix
- Cross-validation model comparison
- Confusion matrix
- ROC curve
- Precision-recall curve
- Feature importance

The figures are available in `reports/figures/`.

## Project Structure

```text
projet_diabetes_ml/
├── app/
│   └── streamlit_app.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
│   └── best_model.joblib
├── notebooks/
│   ├── 01_exploration_donnees.ipynb
│   ├── 02_nettoyage_preprocessing.ipynb
│   ├── 03_entrainement_cross_validation.ipynb
│   ├── 04_evaluation_modele.ipynb
│   └── 05_prediction_nouveau_patient.ipynb
├── reports/
│   ├── figures/
│   └── metrics/
├── src/
├── tests/
├── .gitignore
├── README.md
└── requirements.txt
```

## Installation

Clone the repository:

```bash
git clone https://github.com/azzatrabelsi-source/projet-diabetes-ml.git
cd projet-diabetes-ml
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run the Streamlit Application

The trained model is included in the repository. You can launch the application without training it again:

```bash
python -m streamlit run app/streamlit_app.py
```

Open the local URL displayed in your terminal, usually:

`http://localhost:8501`

## Train the Models

To run the training and hyperparameter optimization workflow:

```bash
python -m src.train
```

This command trains and compares the models, evaluates the selected model, and saves the resulting model and evaluation outputs.

## Run Automated Tests

```bash
python -m pytest -v
```

The test suite covers data loading, data preprocessing, model configuration, and prediction pipelines.

## Limitations and Future Improvements

- The dataset is relatively small.
- The dataset represents a specific population and may not generalize to other populations.
- The model can produce false positive and false negative predictions.
- The model has not been clinically validated.
- Further evaluation on independent and more diverse datasets is necessary.

Potential future improvements include testing additional algorithms, improving model calibration, conducting external validation, and enhancing model interpretability.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Jupyter Notebook
- Streamlit
- Pytest

## Author

**Azza Trabelsi**

Master's Professional in Data Science
Faculty of Sciences of Monastir

GitHub: [azzatrabelsi-source](https://github.com/azzatrabelsi-source)
