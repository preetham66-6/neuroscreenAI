# =============================================================================
# FILE: a5_adress_shap.py
# PURPOSE: SHAP explanation of best Alzheimer's model. Run AFTER a4.
# =============================================================================

import os
import sys
import joblib
import numpy as np
import matplotlib.pyplot as plt

sys.stdout.reconfigure(line_buffering=True)

import shap

MODEL_DIR  = "adress_models"
CHARTS_DIR = "adress_charts"
os.makedirs(CHARTS_DIR, exist_ok=True)

print("[INFO] Loading best ADReSS model...")
best_model      = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
best_model_name = joblib.load(os.path.join(MODEL_DIR, "best_model_name.pkl"))
X_test          = joblib.load(os.path.join(MODEL_DIR, "X_test.pkl"))
X_train         = joblib.load(os.path.join(MODEL_DIR, "X_train.pkl"))
feature_names   = joblib.load(os.path.join(MODEL_DIR, "feature_names.pkl"))
print(f"[OK] Best model: {best_model_name}  |  Features: {len(feature_names)}")

print(f"\n[INFO] Creating SHAP explainer for: {best_model_name}...")

if best_model_name == "Random Forest":
    explainer         = shap.TreeExplainer(best_model)
    shap_values       = np.array(explainer.shap_values(X_test))
    shap_vals_to_plot = shap_values[1] if shap_values.ndim == 3 else shap_values

elif best_model_name == "Logistic Regression":
    explainer         = shap.LinearExplainer(best_model, X_train)
    shap_vals_to_plot = np.array(explainer.shap_values(X_test))

else:
    background        = shap.kmeans(X_train, min(50, X_train.shape[0]))
    explainer         = shap.KernelExplainer(best_model.predict_proba, background)
    shap_values       = np.array(explainer.shap_values(X_test, nsamples=100))
    if shap_values.ndim == 3:
        shap_vals_to_plot = shap_values[1] if shap_values.shape[0] == 2 \
                            else shap_values[:, :, 1]
    else:
        shap_vals_to_plot = shap_values

print("[OK] SHAP values computed.")

shap_vals_to_plot = np.array(shap_vals_to_plot)
if shap_vals_to_plot.ndim == 3:
    shap_vals_to_plot = shap_vals_to_plot[:, :, 0]

mean_shap = np.abs(shap_vals_to_plot).mean(axis=0).flatten().tolist()
importance_pairs = sorted(zip(feature_names, mean_shap), key=lambda x: x[1], reverse=True)

print("\n--- Top NLP Features for Alzheimer's Detection (SHAP) ---")
print(f"  {'Rank':<5} {'Feature':<25} {'Mean |SHAP|'}")
print("  " + "-" * 50)
for rank, (feat, val) in enumerate(importance_pairs, start=1):
    print(f"  {rank:<5} {feat:<25} {val:.5f}")

feat_names = [p[0] for p in importance_pairs][::-1]
feat_vals  = [p[1] for p in importance_pairs][::-1]

fig, ax = plt.subplots(figsize=(10, 7))
bars = ax.barh(feat_names, feat_vals, color="mediumpurple", edgecolor="white")
for bar, val in zip(bars, feat_vals):
    ax.text(bar.get_width() + 0.0005, bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}", va="center", ha="left", fontsize=9)
ax.set_xlabel("Mean |SHAP Value|", fontsize=11)
ax.set_title(f"NLP Feature Importance — {best_model_name}", fontsize=13, fontweight="bold")
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
shap_path = os.path.join(CHARTS_DIR, "shap_importance.png")
plt.savefig(shap_path, bbox_inches="tight", dpi=150)
plt.close()
print(f"\n[OK] Saved: {shap_path}")

joblib.dump(explainer, os.path.join(MODEL_DIR, "shap_explainer.pkl"))
print("[OK] Saved: adress_models/shap_explainer.pkl")

print("\n" + "=" * 60)
print("ADRESS SHAP COMPLETE! Run: a6_adress_save.py")
print("=" * 60)