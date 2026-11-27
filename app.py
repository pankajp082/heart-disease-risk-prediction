import streamlit as st
import pandas as pd
import joblib
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


def resolve_artifact(preferred_name):
    candidates = (
        preferred_name,
        preferred_name.replace(".pkl", " (1).pkl"),
    )
    for candidate in candidates:
        path = BASE_DIR / candidate
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not find {preferred_name}. "
        f"Place it in {BASE_DIR} or use the available numbered copy."
    )


@st.cache_resource
def load_artifacts():
    model = joblib.load(resolve_artifact("knn_heart_model.pkl"))
    scaler = joblib.load(resolve_artifact("heart_scaler.pkl"))
    expected_columns = joblib.load(BASE_DIR / "heart_columns.pkl")
    return model, scaler, list(expected_columns)


model, scaler, expected_columns = load_artifacts()

st.set_page_config(page_title="Heart Disease Risk Prediction", page_icon=":material/favorite:")
st.title("Heart Disease Risk Prediction")
st.markdown("Enter the patient details below to estimate heart-disease risk.")

age = st.slider("Age", 18, 100, 40)
sex = st.selectbox("Sex", ["Male", "Female"])
chest_pain = st.selectbox("Chest Pain Type", ["ATA", "NAP", "TA", "ASY"])
resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", min_value=0, max_value=300, value=120)
cholesterol = st.number_input("Cholesterol (mg/dL)", min_value=0, max_value=700, value=200)
fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dL", [0, 1])
resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
max_hr = st.slider("Max Heart Rate", 60, 220, 150)
exercise_angina = st.selectbox("Exercise-Induced Angina", ["Y", "N"])
oldpeak = st.slider("Oldpeak (ST Depression)", 0.0, 6.0, 1.0, 0.1)
st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

if st.button("Predict"):
    sex_code = "M" if sex == "Male" else "F"
    raw_input = {
        "Age": age,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "MaxHR": max_hr,
        "Oldpeak": oldpeak,
        f"Sex_{sex_code}": 1,
        f"ChestPainType_{chest_pain}": 1,
        f"RestingECG_{resting_ecg}": 1,
        f"ExerciseAngina_{exercise_angina}": 1,
        f"ST_Slope_{st_slope}": 1,
    }

    input_df = pd.DataFrame([raw_input])

    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[expected_columns]
    scaled_input = scaler.transform(input_df)
    prediction = model.predict(scaled_input)[0]

    if prediction == 1:
        st.error("High risk of heart disease")
    else:
        st.success("Low risk of heart disease")

    if hasattr(model, "predict_proba"):
        disease_probability = model.predict_proba(scaled_input)[0]
        disease_class_index = list(model.classes_).index(1)
        st.progress(
            float(disease_probability[disease_class_index]),
            text=f"Estimated disease probability: {disease_probability[disease_class_index]:.1%}",
        )