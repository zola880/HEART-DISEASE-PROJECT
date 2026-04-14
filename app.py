"""
Heart Disease Prediction Web App
Run with: streamlit run app.py
"""

import streamlit as st
import pickle
import numpy as np
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="❤️",
    layout="centered"
)

# Load model and scaler
@st.cache_resource
def load_models():
    with open('models/logistic_regression.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('models/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    return model, scaler

model, scaler = load_models()

# Feature names (for reference)
feature_names = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
    'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal'
]

# Title and description
st.title("❤️ Heart Disease Risk Predictor")
st.markdown("""
This app uses a **machine learning model** to predict the probability of heart disease
based on 13 clinical features. Enter the patient's information below.
""")

st.divider()

# Create two columns for layout
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=20, max_value=100, value=55, step=1)
    sex = st.selectbox("Sex", options=["Female", "Male"], index=1)
    cp = st.selectbox(
        "Chest Pain Type",
        options=["Typical angina", "Atypical angina", "Non-anginal pain", "Asymptomatic"],
        index=3
    )
    trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=80, max_value=200, value=130, step=5)
    chol = st.number_input("Serum Cholesterol (mg/dl)", min_value=100, max_value=600, value=250, step=10)
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=["No", "Yes"], index=0)

with col2:
    restecg = st.selectbox(
        "Resting ECG Results",
        options=["Normal", "ST-T abnormality", "Left ventricular hypertrophy"],
        index=0
    )
    thalach = st.number_input("Maximum Heart Rate Achieved", min_value=60, max_value=220, value=150, step=5)
    exang = st.selectbox("Exercise Induced Angina", options=["No", "Yes"], index=0)
    oldpeak = st.number_input("ST Depression (oldpeak)", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
    slope = st.selectbox(
        "Slope of Peak Exercise ST Segment",
        options=["Upsloping", "Flat", "Downsloping"],
        index=1
    )
    ca = st.slider("Number of Major Vessels (0-3)", min_value=0, max_value=3, value=0, step=1)
    thal = st.selectbox(
        "Thalassemia",
        options=["Normal", "Fixed defect", "Reversible defect"],
        index=0
    )

st.divider()

# Convert categorical inputs to numeric values
sex_map = {"Female": 0, "Male": 1}
cp_map = {"Typical angina": 0, "Atypical angina": 1, "Non-anginal pain": 2, "Asymptomatic": 3}
fbs_map = {"No": 0, "Yes": 1}
restecg_map = {"Normal": 0, "ST-T abnormality": 1, "Left ventricular hypertrophy": 2}
exang_map = {"No": 0, "Yes": 1}
slope_map = {"Upsloping": 1, "Flat": 2, "Downsloping": 3}
thal_map = {"Normal": 3, "Fixed defect": 6, "Reversible defect": 7}

# Build input array in correct order
input_data = [
    age,
    sex_map[sex],
    cp_map[cp],
    trestbps,
    chol,
    fbs_map[fbs],
    restecg_map[restecg],
    thalach,
    exang_map[exang],
    oldpeak,
    slope_map[slope],
    ca,
    thal_map[thal]
]

# Predict button
if st.button("🔍 Predict Heart Disease Risk", type="primary"):
    # Scale and predict
    input_array = np.array(input_data).reshape(1, -1)
    input_scaled = scaler.transform(input_array)
    proba = model.predict_proba(input_scaled)[0, 1]
    pred = model.predict(input_scaled)[0]

    # Display results
    st.subheader("Prediction Result")
    
    if pred == 1:
        st.error(f"⚠️ **High Risk of Heart Disease**")
    else:
        st.success(f"✅ **Low Risk of Heart Disease**")
    
    # Show probability with progress bar
    st.write(f"**Risk Probability:** {proba:.2%}")
    st.progress(proba)
    
    # Interpret the probability
    if proba < 0.3:
        st.info("Low risk. Maintain healthy habits.")
    elif proba < 0.7:
        st.warning("Moderate risk. Consider lifestyle changes and consult a doctor.")
    else:
        st.error("High risk. Please consult a healthcare professional promptly.")

# Optional: show feature importance (using Random Forest feature importances)
with st.expander("ℹ️ About this model"):
    st.write("""
    - **Model used:** Logistic Regression (trained on 303 patients)
    - **Accuracy:** ~87% on test data
    - **ROC AUC:** ~0.95 (excellent discrimination)
    - **Features:** 13 clinical measurements
    - **Data source:** UCI Heart Disease Dataset (Cleveland)
    """)

# Add footer
st.divider()
st.caption("This app is for educational purposes only. Always consult a medical professional for health decisions.")