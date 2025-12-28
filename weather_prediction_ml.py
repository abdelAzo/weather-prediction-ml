# ============================================================
# Machine Learning Weather Prediction – Forecasting the Future
# Author: Azize Kondago
# Description: Supervised ML pipeline with cross-validation
# ============================================================

# ----------------------------
# 1. IMPORT LIBRARIES
# ----------------------------
import pandas as pd
import numpy as np

import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB

# ----------------------------
# 2. LOAD DATASET
# ----------------------------
data = pd.read_csv("/content/drive/MyDrive/DATASET/seattle-weather.csv")

# ----------------------------
# 3. DATA VALIDATION
# ----------------------------
print(data.info())
print("\nMissing values:\n", data.isnull().sum())

data["date"] = pd.to_datetime(data["date"])
print("\nUnique values per column:\n", data.nunique())

# ----------------------------
# 4. EXPLORATORY DATA ANALYSIS
# ----------------------------
plt.figure(figsize=(10, 5))
sns.countplot(x="weather", data=data, palette="ch:start=.2,rot=-.3")
plt.title("Weather Category Distribution")
plt.show()

px.line(data, x="date", y="temp_max", title="Maximum Temperature Over Time").show()
px.line(data, x="date", y="wind", title="Wind Speed Over Time").show()

sns.pairplot(data.drop("date", axis=1), hue="weather", palette="YlOrBr")
plt.show()

# ----------------------------
# 5. DATA PREPROCESSING
# ----------------------------
le = LabelEncoder()
data["weather"] = le.fit_transform(data["weather"])

X = data.drop(["date", "weather"], axis=1)
y = data["weather"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ----------------------------
# 6. MODEL DEFINITIONS
# ----------------------------
models = {
    "Logistic Regression": LogisticRegression(random_state=0),
    "SVM (Linear Kernel)": SVC(kernel="linear", random_state=0),
    "Gaussian Naive Bayes": GaussianNB()
}

# ----------------------------
# 7. CROSS-VALIDATION
# ----------------------------
print("\n===== CROSS-VALIDATION RESULTS (5-FOLD) =====")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

cv_results = {}

for name, model in models.items():
    scores = cross_val_score(
        model,
        scaler.fit_transform(X),
        y,
        cv=cv,
        scoring="accuracy"
    )
    cv_results[name] = (scores.mean(), scores.std())
    print(f"{name}: Mean Accuracy = {scores.mean():.4f}, Std = {scores.std():.4f}")

# ----------------------------
# 8. TRAIN–TEST EVALUATION
# ----------------------------
print("\n===== TRAIN–TEST EVALUATION =====")

test_results = {}

for name, model in models.items():
    print(f"\n--- {name} ---")
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    test_results[name] = acc
    
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix – {name}")
    plt.show()
    
    print("Test Accuracy:", acc)
    print("Classification Report:\n", classification_report(y_test, y_pred))

# ----------------------------
# 9. MODEL COMPARISON SUMMARY
# ----------------------------
summary = pd.DataFrame({
    "CV Mean Accuracy": {k: v[0] for k, v in cv_results.items()},
    "CV Std Dev": {k: v[1] for k, v in cv_results.items()},
    "Test Accuracy": test_results
})

print("\n===== MODEL COMPARISON SUMMARY =====")
print(summary)

# ----------------------------
# 10. EXTERNAL DATASET TEST
# ----------------------------
external_data = pd.read_csv("/content/drive/MyDrive/DATASET/seattle-weather.csv")

external_data["weather"] = le.fit_transform(external_data["weather"])

X_ext = external_data.drop(["date", "weather"], axis=1)
y_ext = external_data["weather"]

X_ext_scaled = scaler.fit_transform(X_ext)

predictions = pd.DataFrame({
    "Date": external_data["date"],
    "True Weather": le.inverse_transform(y_ext)
})

for name, model in models.items():
    model.fit(X_ext_scaled, y_ext)
    preds = model.predict(X_ext_scaled)
    predictions[name] = le.inverse_transform(preds)

print("\n===== EXTERNAL DATASET PREDICTIONS =====")
print(predictions)

# ----------------------------
# END OF SCRIPT
# ----------------------------
