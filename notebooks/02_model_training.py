"""
Notebook 2: Model Training, Evaluation, and Saving (Corrected)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, roc_curve, classification_report

# Create folders if not exist (safe)
os.makedirs('models', exist_ok=True)
os.makedirs('reports/figures', exist_ok=True)

# 1. Load cleaned data
df = pd.read_csv('data/processed/heart_cleaned.csv')
print(f"Data loaded: {df.shape}")

# Quick check for NaNs (should be 0)
if df.isnull().sum().sum() > 0:
    print("Warning: NaNs found. Dropping rows.")
    df = df.dropna()

# 2. Split features and target
X = df.drop('target', axis=1)
y = df['target']

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Training size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

# 4. Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save scaler
with open('models/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("Scaler saved to models/scaler.pkl")

# 5. Logistic Regression
log_reg = LogisticRegression(random_state=42)
log_reg.fit(X_train_scaled, y_train)
y_pred_lr = log_reg.predict(X_test_scaled)
y_pred_proba_lr = log_reg.predict_proba(X_test_scaled)[:, 1]

accuracy_lr = accuracy_score(y_test, y_pred_lr)
precision_lr = precision_score(y_test, y_pred_lr)
recall_lr = recall_score(y_test, y_pred_lr)
f1_lr = f1_score(y_test, y_pred_lr)
roc_auc_lr = roc_auc_score(y_test, y_pred_proba_lr)

print("\n=== Logistic Regression ===")
print(f"Accuracy: {accuracy_lr:.4f}, Precision: {precision_lr:.4f}, Recall: {recall_lr:.4f}, F1: {f1_lr:.4f}, ROC AUC: {roc_auc_lr:.4f}")

# Save model
with open('models/logistic_regression.pkl', 'wb') as f:
    pickle.dump(log_reg, f)
print("Logistic Regression model saved to models/logistic_regression.pkl")

# Confusion matrix plot (no show, just save)
cm = confusion_matrix(y_test, y_pred_lr)
plt.figure()
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix - Logistic Regression')
plt.savefig('reports/figures/confusion_matrix_lr.png', dpi=100, bbox_inches='tight')
plt.close()  # close instead of show

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_pred_proba_lr)
plt.figure()
plt.plot(fpr, tpr, label=f'Logistic Regression (AUC = {roc_auc_lr:.3f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.savefig('reports/figures/roc_curve_lr.png', dpi=100, bbox_inches='tight')
plt.close()

# 6. Random Forest
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train, y_train)  # No scaling needed
y_pred_rf = rf.predict(X_test)
y_pred_proba_rf = rf.predict_proba(X_test)[:, 1]

accuracy_rf = accuracy_score(y_test, y_pred_rf)
roc_auc_rf = roc_auc_score(y_test, y_pred_proba_rf)

print("\n=== Random Forest ===")
print(f"Accuracy: {accuracy_rf:.4f}, ROC AUC: {roc_auc_rf:.4f}")
print(classification_report(y_test, y_pred_rf))

# Save model
with open('models/random_forest.pkl', 'wb') as f:
    pickle.dump(rf, f)
print("Random Forest model saved to models/random_forest.pkl")

# 7. Comparison & save metrics
comparison = pd.DataFrame({
    'Model': ['Logistic Regression', 'Random Forest'],
    'Accuracy': [accuracy_lr, accuracy_rf],
    'ROC AUC': [roc_auc_lr, roc_auc_rf]
})
print("\n=== Model Comparison ===")
print(comparison)

# Save metrics to text file
with open('reports/metrics.txt', 'w') as f:
    f.write("Heart Disease Prediction - Model Metrics\n")
    f.write("======================================\n\n")
    f.write("Logistic Regression:\n")
    f.write(f"  Accuracy:  {accuracy_lr:.4f}\n")
    f.write(f"  Precision: {precision_lr:.4f}\n")
    f.write(f"  Recall:    {recall_lr:.4f}\n")
    f.write(f"  F1 Score:  {f1_lr:.4f}\n")
    f.write(f"  ROC AUC:   {roc_auc_lr:.4f}\n\n")
    f.write("Random Forest:\n")
    f.write(f"  Accuracy:  {accuracy_rf:.4f}\n")
    f.write(f"  ROC AUC:   {roc_auc_rf:.4f}\n")

print("\nMetrics saved to reports/metrics.txt")
print("Plots saved to reports/figures/ (no pop-ups)")
print("\n=== NOTEBOOK 2 COMPLETE ===")