"""
Notebook 1: Data loading, cleaning, EDA, and saving (Corrected)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create folders
os.makedirs('data/raw', exist_ok=True)
os.makedirs('data/processed', exist_ok=True)
os.makedirs('models', exist_ok=True)
os.makedirs('reports/figures', exist_ok=True)

# 1. Load raw data
raw_path = 'data/raw/heart.csv'
if not os.path.exists(raw_path):
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
    column_names = [
        'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
        'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
    ]
    df_raw = pd.read_csv(url, names=column_names, na_values='?')
    df_raw.to_csv(raw_path, index=False)
    print(f"Raw data saved to {raw_path}")
else:
    df_raw = pd.read_csv(raw_path)
    print(f"Raw data loaded from {raw_path}")

print(f"Shape: {df_raw.shape}")
print(df_raw.head())

# 2. Explore missing values
print("\nMissing values per column:")
print(df_raw.isnull().sum())

# 3. Clean data (no inplace, no chained assignment)
df_clean = df_raw.copy()

# Fill missing values using direct assignment
df_clean['ca'] = df_clean['ca'].fillna(df_clean['ca'].median())
df_clean['thal'] = df_clean['thal'].fillna(df_clean['thal'].median())

# Verify no missing values remain
print("\nMissing values after cleaning:")
print(df_clean.isnull().sum())
assert df_clean.isnull().sum().sum() == 0, "Still missing values!"

# Binarize target (0 = no disease, 1 = disease)
df_clean['target'] = (df_clean['target'] > 0).astype(int)

# 4. Save cleaned data
processed_path = 'data/processed/heart_cleaned.csv'
df_clean.to_csv(processed_path, index=False)
print(f"\nCleaned data saved to {processed_path}")
print(f"Target distribution:\n{df_clean['target'].value_counts()}")

# 5. Visualizations (saving only, no blocking show())
plt.figure()
sns.histplot(data=df_clean, x='age', hue='target', bins=20, kde=True, palette='Set1')
plt.title('Age Distribution by Heart Disease')
plt.savefig('reports/figures/age_distribution.png', dpi=100, bbox_inches='tight')
plt.close()  # close instead of show

plt.figure()
corr = df_clean.corr()
sns.heatmap(corr, annot=False, cmap='coolwarm', linewidths=0.5)
plt.title('Feature Correlations')
plt.savefig('reports/figures/correlation_heatmap.png', dpi=100, bbox_inches='tight')
plt.close()

plt.figure()
pd.crosstab(df_clean['cp'], df_clean['target']).plot(kind='bar', stacked=True)
plt.title('Chest Pain Type vs Heart Disease')
plt.xlabel('Chest Pain Type (cp)')
plt.ylabel('Count')
plt.legend(['No Disease', 'Disease'])
plt.savefig('reports/figures/cp_vs_target.png', dpi=100, bbox_inches='tight')
plt.close()

print("\nVisualizations saved to reports/figures/ (no pop-ups)")

# 6. Summary
print("\n=== SUMMARY ===")
print(f"Total patients: {len(df_clean)}")
print(f"With heart disease: {df_clean['target'].sum()} ({df_clean['target'].mean()*100:.1f}%)")
print(f"Without heart disease: {(1-df_clean['target']).sum()} ({(1-df_clean['target']).mean()*100:.1f}%)")
print(f"Features: {list(df_clean.columns[:-1])}")