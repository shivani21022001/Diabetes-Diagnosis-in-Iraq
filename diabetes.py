# Name: Shivani Gadipe
# Date: 10 June 2025 
# Assignment: Final Project - Diabetes Prediction using ML Strategies  
# Course: Machine Learning in Real World Challenges

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.utils.class_weight import compute_class_weight
from sklearn.dummy import DummyClassifier
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from scipy.stats import zscore

# Load and clean dataset
df = pd.read_csv("Dataset of Diabetes .csv")
df['CLASS'] = df['CLASS'].str.strip()
df = df.drop(columns=['ID', 'No_Pation', 'Gender'])
X = df.drop(columns=['CLASS'])
y = df['CLASS'].replace({'N': 0, 'Y': 1, 'P': 2})

# Split data
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)

# Evaluation function
def evaluate_model(X_tr, y_tr, X_te, y_te, model):
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    return {
        'Accuracy': round(accuracy_score(y_te, y_pred), 4),
        'Precision': round(precision_score(y_te, y_pred, average='weighted', zero_division=0), 4),
        'Recall': round(recall_score(y_te, y_pred, average='weighted'), 4),
        'F1 Score': round(f1_score(y_te, y_pred, average='weighted'), 4)
    }

# Models decleration 
models = {
    'Random Forest': RandomForestClassifier(random_state=42),
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'SVM': SVC()
}

results = []

for name, model in models.items():
    results.append({
        "Strategy": "Raw (No Strategy)",  
        "Model": name,
        **evaluate_model(X_train, y_train, X_test, y_test, model)
    })

# ---- All models evaluated ----
results_df = pd.DataFrame(results)

# Print raw model results 
print("\n<--- Raw Model Results (Before Any Strategy) --->")
print(
    results_df[results_df["Strategy"] == "Raw (No Strategy)"]
    .drop(columns=["Strategy"])
    .to_string(index=False)
)

# Challenge 1: Class Imbalance
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# SMOTE
X_sm, y_sm = SMOTE(random_state=42).fit_resample(X_train_scaled, y_train)
for name, model in models.items():
    results.append({"Strategy": "SMOTE", "Model": name, **evaluate_model(X_sm, y_sm, X_test_scaled, y_test, model)})

# Under-sampling
X_us, y_us = RandomUnderSampler(random_state=42).fit_resample(X_train_scaled, y_train)
for name, model in models.items():
    results.append({"Strategy": "UnderSampling", "Model": name, **evaluate_model(X_us, y_us, X_test_scaled, y_test, model)})

# Class weighting (
weights = compute_class_weight(class_weight='balanced', classes=np.unique(y_train), y=y_train)
cw_dict = dict(zip(np.unique(y_train), weights))
for name, model in models.items():
    results.append({"Strategy": "ClassWeighting", "Model": name, **evaluate_model(X_train_scaled, y_train, X_test_scaled, y_test, model)})

# Challenge 2: Outliers
# Winsorization
X_winsor = X_train.copy()
for col in X_winsor.columns:
    q_low = X_winsor[col].quantile(0.01)
    q_hi = X_winsor[col].quantile(0.99)
    X_winsor[col] = np.clip(X_winsor[col], q_low, q_hi)
X_winsor_scaled = scaler.fit_transform(X_winsor)
for name, model in models.items():
    results.append({"Strategy": "Winsorization", "Model": name, **evaluate_model(X_winsor_scaled, y_train, X_test_scaled, y_test, model)})

# Z-score filtering
z_scores = np.abs(zscore(X_train))
mask = (z_scores < 3).all(axis=1)
X_z, y_z = X_train[mask], y_train[mask]
X_z_scaled = scaler.fit_transform(X_z)
for name, model in models.items():
    results.append({"Strategy": "Z-score", "Model": name, **evaluate_model(X_z_scaled, y_z, X_test_scaled, y_test, model)})

# Robust Scaler
scaler_robust = RobustScaler()
X_train_rob = scaler_robust.fit_transform(X_train)
X_test_rob = scaler_robust.transform(X_test)
for name, model in models.items():
    results.append({"Strategy": "Robust Scaling", "Model": name, **evaluate_model(X_train_rob, y_train, X_test_rob, y_test, model)})

# Challenge 3: Feature Scaling
# MinMax
scaler_mm = MinMaxScaler()
X_train_mm = scaler_mm.fit_transform(X_train)
X_test_mm = scaler_mm.transform(X_test)
for name, model in models.items():
    results.append({"Strategy": "MinMax", "Model": name, **evaluate_model(X_train_mm, y_train, X_test_mm, y_test, model)})

# Standard
X_train_std = scaler.fit_transform(X_train)
X_test_std = scaler.transform(X_test)
for name, model in models.items():
    results.append({"Strategy": "Standard", "Model": name, **evaluate_model(X_train_std, y_train, X_test_std, y_test, model)})

# Robust
for name, model in models.items():
    results.append({"Strategy": "Robust", "Model": name, **evaluate_model(X_train_rob, y_train, X_test_rob, y_test, model)})

# Baseline
baseline = DummyClassifier(strategy="most_frequent")
baseline_result = evaluate_model(X_train, y_train, X_test, y_test, baseline)
results.append({"Strategy": "Most Frequent", "Model": "DummyClassifier", **baseline_result})

# Final results
results_df = pd.DataFrame(results)
results_df.to_csv("Complete_results.csv", index=False)

# <--- Display separate tables --->
print("\n<--- Class Imbalance Results --->")
print(results_df[results_df["Strategy"].isin(["SMOTE", "UnderSampling", "ClassWeighting"])]
      .to_string(index=False))

print("\n<--- Outlier Handling Results --->")
print(results_df[results_df["Strategy"].isin(["Winsorization", "Z-score", "Robust Scaling"])]
      .to_string(index=False))

print("\n<--- Feature Scaling Results --->")
print(results_df[results_df["Strategy"].isin(["MinMax", "Standard", "Robust"])]
      .to_string(index=False))

print("\n<--- Baseline Result --->")
print(results_df[results_df["Strategy"] == "Most Frequent"]
      .to_string(index=False))
