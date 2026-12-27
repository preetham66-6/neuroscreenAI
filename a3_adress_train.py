# =============================================================================
# FILE: a3_adress_train.py
# PURPOSE: Train 4 ML models on ADReSS NLP features. Run AFTER a2.
# =============================================================================

import os
import sys
import joblib
import pandas as pd

sys.stdout.reconfigure(line_buffering=True)

from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

MODEL_DIR = "adress_models"

print("[INFO] Loading preprocessed ADReSS data...")
X_train = joblib.load(os.path.join(MODEL_DIR, "X_train.pkl"))
X_test  = joblib.load(os.path.join(MODEL_DIR, "X_test.pkl"))
y_train = joblib.load(os.path.join(MODEL_DIR, "y_train.pkl"))
y_test  = joblib.load(os.path.join(MODEL_DIR, "y_test.pkl"))
print(f"[OK] Training: {X_train.shape[0]} samples x {X_train.shape[1]} features")
print(f"[OK] Test    : {X_test.shape[0]} samples")

models = {
    "SVM"                : SVC(kernel="rbf", C=1, random_state=42, probability=True),
    "KNN"                : KNeighborsClassifier(n_neighbors=5),
    "Random Forest"      : RandomForestClassifier(n_estimators=100, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42)
}

results = {}
trained = {}

print("\n[INFO] Training all 4 models...\n")
for name, mdl in models.items():
    print(f"  Training: {name}...")
    mdl.fit(X_train, y_train)
    acc = accuracy_score(y_test, mdl.predict(X_test))
    results[name] = round(acc * 100, 2)
    trained[name] = mdl
    print(f"  [OK] {name} — {acc*100:.2f}%")

results_df = pd.DataFrame(list(results.items()), columns=["Model", "Accuracy (%)"])
results_df = results_df.sort_values("Accuracy (%)", ascending=False).reset_index(drop=True)
results_df.index += 1

print("\n" + "=" * 45)
print("   ADRESS MODEL COMPARISON TABLE")
print("=" * 45)
print(results_df.to_string())
print("=" * 45)

best_model_name = results_df.iloc[0]["Model"]
best_model      = trained[best_model_name]
print(f"\n[RESULT] Best: {best_model_name}  ({results_df.iloc[0]['Accuracy (%)']}%)")

for name, mdl in trained.items():
    fname = name.replace(" ", "_") + ".pkl"
    joblib.dump(mdl, os.path.join(MODEL_DIR, fname))
    print(f"  Saved: adress_models/{fname}")

joblib.dump(best_model,      os.path.join(MODEL_DIR, "best_model.pkl"))
joblib.dump(best_model_name, os.path.join(MODEL_DIR, "best_model_name.pkl"))

print("\n" + "=" * 60)
print("ADRESS TRAINING COMPLETE! Run: a4_adress_evaluate.py")
print("=" * 60)