"""
Notebook 3: Load model and make predictions on new patients (Corrected)
"""

import pickle
import numpy as np
import pandas as pd
import os

# Check if model files exist
if not os.path.exists('models/logistic_regression.pkl'):
    print("Error: Model not found. Please run notebook 2 first.")
    exit(1)
if not os.path.exists('models/scaler.pkl'):
    print("Error: Scaler not found. Please run notebook 2 first.")
    exit(1)

with open('models/logistic_regression.pkl', 'rb') as f:
    model = pickle.load(f)
with open('models/scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
print("Model and scaler loaded successfully.")

feature_names = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
                 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']

def predict_heart_disease(patient_data):
    """Returns (prediction, probability) for a single patient."""
    input_array = np.array(patient_data).reshape(1, -1)
    input_scaled = scaler.transform(input_array)
    proba = model.predict_proba(input_scaled)[0, 1]
    pred = model.predict(input_scaled)[0]
    return pred, proba

# Example 1: Healthy patient
healthy = [45, 0, 0, 120, 180, 0, 0, 150, 0, 0.5, 1, 0, 2]
pred, prob = predict_heart_disease(healthy)
print("\n=== Healthy Patient ===")
print(f"Prediction: {'Heart Disease' if pred else 'No Heart Disease'}")
print(f"Risk probability: {prob:.2%}")

# Example 2: High-risk patient
high_risk = [60, 1, 3, 150, 280, 1, 2, 110, 1, 2.5, 2, 2, 7]
pred, prob = predict_heart_disease(high_risk)
print("\n=== High-Risk Patient ===")
print(f"Prediction: {'Heart Disease' if pred else 'No Heart Disease'}")
print(f"Risk probability: {prob:.2%}")

# Optional: Test a custom patient by changing the values below
# custom_patient = [55, 1, 2, 130, 250, 0, 1, 140, 0, 1.2, 2, 1, 3]
# pred, prob = predict_heart_disease(custom_patient)
# print("\n=== Custom Patient ===")
# print(f"Prediction: {'Heart Disease' if pred else 'No Heart Disease'}")
# print(f"Risk probability: {prob:.2%}")

print("\n=== NOTEBOOK 3 COMPLETE ===")
print("To test your own patient, uncomment the 'custom_patient' lines and modify the values.")
