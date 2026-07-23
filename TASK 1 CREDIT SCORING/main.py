import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
import joblib
import os

print("=" * 50)
print("CodeAlpha - Credit Scoring Model")
print("=" * 50)

# ===========================
# Load Dataset
# ===========================
df = pd.read_csv("DATASET/GermanCredit.csv")

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns)

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nStatistical Summary:")
print(df.describe())

# ===========================
# Encode Categorical Columns
# ===========================
encoder = LabelEncoder()

for col in df.select_dtypes(include="object").columns:
    df[col] = encoder.fit_transform(df[col])

print("\nEncoded Dataset:")
print(df.head())

# ===========================
# Features & Target
# ===========================
X = df.drop("credit_risk", axis=1)
y = df["credit_risk"]

# ===========================
# Train Test Split
# ===========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
)

# ===========================
# Train Model
# ===========================
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
)

model.fit(X_train, y_train)

# ===========================
# Predictions
# ===========================
y_pred = model.predict(X_test)

# ===========================
# Evaluation
# ===========================
print("\nAccuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1 Score :", f1_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ===========================
# Save Model
# ===========================
os.makedirs("MODELS", exist_ok=True)

joblib.dump(model, "MODELS/credit_scoring_model.pkl")

print("\nModel saved successfully!")
print("Location: MODELS/credit_scoring_model.pkl")
import matplotlib.pyplot as plt
import seaborn as sns

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
import os

os.makedirs("OUTPUT", exist_ok=True)
plt.savefig("OUTPUT/confusion_matrix.png")
plt.show()
feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

plt.figure(figsize=(10,6))
sns.barplot(
    x="Importance",
    y="Feature",
    data=feature_importance
)

plt.title("Feature Importance")
plt.tight_layout()
plt.savefig("OUTPUT/feature_importance.png")
plt.show()