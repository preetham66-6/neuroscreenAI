# =============================================================================
# FILE: a4_adress_evaluate.py
# PURPOSE: 5-metric evaluation + confusion matrices + ROC curves.
#          Run AFTER a3_adress_train.py
# =============================================================================

import os
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sys.stdout.reconfigure(line_buffering=True)

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve
)

MODEL_DIR  = "adress_models"
CHARTS_DIR = "adress_charts"
os.makedirs(CHARTS_DIR, exist_ok=True)

print("[INFO] Loading test data and ADReSS models...")
X_test = joblib.load(os.path.join(MODEL_DIR, "X_test.pkl"))
y_test = joblib.load(os.path.join(MODEL_DIR, "y_test.pkl"))

model_files = {
    "SVM": "SVM.pkl", "KNN": "KNN.pkl",
    "Random Forest": "Random_Forest.pkl",
    "Logistic Regression": "Logistic_Regression.pkl"
}
models = {name: joblib.load(os.path.join(MODEL_DIR, fname))
          for name, fname in model_files.items()}
print("[OK] All models loaded.\n")

results = []
for name, mdl in models.items():
    y_pred = mdl.predict(X_test)
    try:    y_prob = mdl.predict_proba(X_test)[:, 1]
    except: y_prob = y_pred.astype(float)

    results.append({
        "Model"        : name,
        "Accuracy (%)" : round(accuracy_score(y_test, y_pred) * 100, 2),
        "Precision (%)": round(precision_score(y_test, y_pred, zero_division=0) * 100, 2),
        "Recall (%)"   : round(recall_score(y_test, y_pred, zero_division=0) * 100, 2),
        "F1 Score (%)" : round(f1_score(y_test, y_pred, zero_division=0) * 100, 2),
        "ROC-AUC"      : round(roc_auc_score(y_test, y_prob), 4),
    })
    print(f"  [{name}]  Acc={results[-1]['Accuracy (%)']:.1f}%  "
          f"F1={results[-1]['F1 Score (%)']:.1f}%  AUC={results[-1]['ROC-AUC']:.4f}")

results_df = pd.DataFrame(results).sort_values("F1 Score (%)", ascending=False)
results_df = results_df.reset_index(drop=True)
results_df.index += 1
print("\n" + "=" * 80)
print("              ADRESS FULL MODEL COMPARISON TABLE")
print("=" * 80)
print(results_df.to_string())
print("=" * 80)

# Confusion matrices
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
for i, (name, mdl) in enumerate(models.items()):
    cm = confusion_matrix(y_test, mdl.predict(X_test))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Purples",
                xticklabels=["Control", "Dementia"],
                yticklabels=["Control", "Dementia"],
                ax=axes.flatten()[i])
    axes.flatten()[i].set_title(f"{name}\nConfusion Matrix", fontsize=13, fontweight="bold")
    axes.flatten()[i].set_xlabel("Predicted Label")
    axes.flatten()[i].set_ylabel("Actual Label")

plt.suptitle("ADReSS Confusion Matrices", fontsize=15, fontweight="bold", y=1.01)
plt.tight_layout()
cm_path = os.path.join(CHARTS_DIR, "confusion_matrices.png")
plt.savefig(cm_path, bbox_inches="tight", dpi=150)
plt.close()
print(f"\n[OK] Saved: {cm_path}")

# ROC curves
plt.figure(figsize=(9, 7))
for i, (name, mdl) in enumerate(models.items()):
    try:    y_prob = mdl.predict_proba(X_test)[:, 1]
    except: y_prob = mdl.predict(X_test).astype(float)
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_score   = roc_auc_score(y_test, y_prob)
    plt.plot(fpr, tpr, linestyle=["-","--","-.",":" ][i], linewidth=2,
             label=f"{name} (AUC={auc_score:.4f})")

plt.plot([0,1],[0,1],"k--",linewidth=1,label="Random (AUC=0.5)")
plt.xlabel("False Positive Rate", fontsize=11)
plt.ylabel("True Positive Rate", fontsize=11)
plt.title("ADReSS ROC Curves", fontsize=14, fontweight="bold")
plt.legend(loc="lower right", fontsize=10)
plt.grid(True, alpha=0.3)
roc_path = os.path.join(CHARTS_DIR, "roc_curves.png")
plt.savefig(roc_path, bbox_inches="tight", dpi=150)
plt.close()
print(f"[OK] Saved: {roc_path}")

print("\n" + "=" * 60)
print("ADRESS EVALUATION COMPLETE! Run: a5_adress_shap.py")
print("=" * 60)