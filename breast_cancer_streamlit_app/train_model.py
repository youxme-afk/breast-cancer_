import joblib
import pandas as pd
from pathlib import Path
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier

BASE = Path(".")

# โหลด dataset สาธารณะ Wisconsin Breast Cancer
dataset = load_breast_cancer(as_frame=True)
X = dataset.data
y = dataset.target

# บันทึกเป็น CSV เพื่อใช้แนบในโปรเจกต์
df = X.copy()
df["target"] = y
df.to_csv(BASE / "breast_cancer_data.csv", index=False)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ))
])

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=dataset.target_names)
cm = confusion_matrix(y_test, y_pred)

metrics_text = f"""Accuracy: {acc:.4f}

Classification Report:
{report}

Confusion Matrix:
{cm}
"""

(BASE / "metrics.txt").write_text(metrics_text, encoding="utf-8")
joblib.dump(model, BASE / "model.pkl")

print("Training complete.")
print(metrics_text)
print("Saved: breast_cancer_data.csv, model.pkl, metrics.txt")
