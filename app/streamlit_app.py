
"""Application Streamlit de prédiction du diabète."""

import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Ajouter la racine du projet au chemin Python.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import MODEL_PATH


st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="wide",
)

st.title("🩺 Diabetes Prediction")
st.write(
    "Application éducative de prédiction du diabète "
    "à partir d'un modèle de Machine Learning."
)

st.warning(
    "Attention : cet outil est uniquement éducatif. "
    "Il ne remplace pas un diagnostic médical ni l'avis d'un professionnel de santé."
)


@st.cache_resource
def load_model():
    """Charge le modèle entraîné."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {MODEL_PATH}. "
            "Exécutez d'abord python -m src.train."
        )

    return joblib.load(MODEL_PATH)


try:
    model = load_model()
except Exception as error:
    st.error(f"Impossible de charger le modèle : {error}")
    st.stop()


st.subheader("Informations du patient")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        pregnancies = st.number_input(
            "Nombre de grossesses",
            min_value=0,
            max_value=20,
            value=1,
        )

        glucose = st.number_input(
            "Glucose (mg/dL)",
            min_value=0.0,
            max_value=300.0,
            value=120.0,
        )

        blood_pressure = st.number_input(
            "Pression artérielle diastolique (mmHg)",
            min_value=0.0,
            max_value=200.0,
            value=70.0,
        )

        skin_thickness = st.number_input(
            "Épaisseur du pli cutané (mm)",
            min_value=0.0,
            max_value=100.0,
            value=20.0,
        )

    with col2:
        insulin = st.number_input(
            "Insuline (mu U/mL)",
            min_value=0.0,
            max_value=1000.0,
            value=80.0,
        )

        bmi = st.number_input(
            "IMC (BMI)",
            min_value=0.0,
            max_value=100.0,
            value=25.0,
        )

        diabetes_pedigree = st.number_input(
            "Fonction pedigree diabétique",
            min_value=0.0,
            max_value=3.0,
            value=0.5,
        )

        age = st.number_input(
            "Âge (années)",
            min_value=1,
            max_value=120,
            value=30,
        )

    submitted = st.form_submit_button(
        "Effectuer la prédiction",
        use_container_width=True,
    )


if submitted:

    input_data = pd.DataFrame(
        [[
            pregnancies,
            glucose,
            blood_pressure,
            skin_thickness,
            insulin,
            bmi,
            diabetes_pedigree,
            age,
        ]],
        columns=[
            "Pregnancies",
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
            "DiabetesPedigreeFunction",
            "Age",
        ],
    )

    # Dans le dataset, ces zéros sont traités comme des valeurs manquantes.
    invalid_zero_columns = [
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
    ]

    input_data[invalid_zero_columns] = (
        input_data[invalid_zero_columns].replace(0, float("nan"))
    )

    prediction = int(model.predict(input_data)[0])
    probability = float(model.predict_proba(input_data)[0][1])

    st.divider()
    st.subheader("Résultat de la prédiction")

    st.metric(
        "Probabilité estimée par le modèle",
        f"{probability * 100:.1f} %",
    )

    st.progress(probability)

    if prediction == 1:
        st.warning(
            "Le modèle classe cet exemple dans la catégorie "
            "« diabète prédit »."
        )
    else:
        st.success(
            "Le modèle classe cet exemple dans la catégorie "
            "« absence de diabète prédit »."
        )

    st.caption(
        "Cette sortie est une estimation statistique produite par un "
        "modèle entraîné sur le dataset Pima Indians Diabetes. "
        "Elle ne constitue ni un diagnostic ni une évaluation clinique."
    )

