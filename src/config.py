"""Configuration centrale du projet : chemins, constantes, paramètres."""
from pathlib import Path

# --- Chemins -----------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw" / "diabetes.csv"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"
METRICS_DIR = ROOT / "reports" / "metrics"
MODEL_PATH = MODELS_DIR / "best_model.joblib"

# --- Données -----------------------------------------------------------
TARGET = "Outcome"
# Colonnes où un 0 est physiologiquement impossible (= valeur manquante)
COLS_ZERO_INVALIDE = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

# --- Paramètres ML -----------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
