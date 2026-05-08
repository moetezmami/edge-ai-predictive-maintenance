import numpy as np
import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

df = pd.read_csv("ml_model/sensor_dataset.csv")

X = df[["temperature", "vibration", "current"]].values
y = df["label"].values

# 80/20 train-test split, stratified to preserve class balance
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42
)

print("🔄 Training...")
model.fit(X_train, y_train)

y_pred   = model.predict(X_test)
accuracy = (y_pred == y_test).mean() * 100

print(f"✅ Accuracy: {accuracy:.2f}%")
print(classification_report(y_test, y_pred, target_names=["Normal", "Anomaly"]))

cm = confusion_matrix(y_test, y_pred)
print(f"Confusion matrix:")
print(f"  TN: {cm[0][0]}  FP: {cm[0][1]}")
print(f"  FN: {cm[1][0]}  TP: {cm[1][1]}")

with open("ml_model/model.pkl", "wb") as f:
    pickle.dump(model, f)

print("💾 Saved → ml_model/model.pkl")
