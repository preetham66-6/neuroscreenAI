# =============================================================================
# FILE: a6_adress_save.py
# PURPOSE: Save final Alzheimer's model for app.py. Run AFTER a5.
# =============================================================================

import os
import sys
import joblib

sys.stdout.reconfigure(line_buffering=True)

MODEL_DIR = "adress_models"

print("[INFO] Loading best ADReSS model and scaler...")
best_model      = joblib.load(os.path.join(MODEL_DIR, "best_model.pkl"))
best_model_name = joblib.load(os.path.join(MODEL_DIR, "best_model_name.pkl"))
scaler          = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
feature_names   = joblib.load(os.path.join(MODEL_DIR, "feature_names.pkl"))

print(f"[OK] Model: {best_model_name}  ({type(best_model).__name__})")
print(f"[OK] Features: {len(feature_names)}")
print("\n--- Features ---")
for i, name in enumerate(feature_names, start=1):
    print(f"  {i:2}. {name}")

print("\n[INFO] Saving final files for app.py...")

final_model_path    = os.path.join(MODEL_DIR, "final_model.pkl")
final_scaler_path   = os.path.join(MODEL_DIR, "final_scaler.pkl")
final_features_path = os.path.join(MODEL_DIR, "final_features.pkl")
model_name_path     = os.path.join(MODEL_DIR, "final_model_name.txt")

joblib.dump(best_model,    final_model_path)
joblib.dump(scaler,        final_scaler_path)
joblib.dump(feature_names, final_features_path)
with open(model_name_path, "w") as f:
    f.write(best_model_name)

print(f"[OK] {final_model_path}")
print(f"[OK] {final_scaler_path}")
print(f"[OK] {final_features_path}")
print(f"[OK] {model_name_path}")

# Verify
loaded_model    = joblib.load(final_model_path)
loaded_features = joblib.load(final_features_path)
print(f"\n[OK] Verified: {type(loaded_model).__name__}, {len(loaded_features)} features")

# Quick test
X_test = joblib.load(os.path.join(MODEL_DIR, "X_test.pkl"))
y_test = joblib.load(os.path.join(MODEL_DIR, "y_test.pkl"))
preds  = loaded_model.predict(X_test[:3])
probs  = loaded_model.predict_proba(X_test[:3])
label_map = {0: "Control", 1: "Dementia"}

print("\n  Sample | Actual    | Predicted | Confidence")
print("  " + "-" * 55)
for i in range(min(3, len(y_test))):
    actual    = label_map[int(y_test[i])]
    predicted = label_map[int(preds[i])]
    conf      = probs[i][int(preds[i])] * 100
    match     = "[CORRECT]" if actual == predicted else "[WRONG]"
    print(f"  {i+1}      | {actual:<9} | {predicted:<9} | {conf:.1f}%  {match}")

print("\n" + "=" * 60)
print("ADRESS MODEL SAVED! Run: python -m streamlit run app.py")
print("=" * 60)