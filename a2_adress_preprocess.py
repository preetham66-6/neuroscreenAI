# =============================================================================
# FILE: a2_adress_preprocess.py
# PURPOSE: Load transcript files, extract 12 NLP features, scale, split.
#          Run AFTER create_demo_adress_data.py, BEFORE a3_adress_train.py
# =============================================================================

import os
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

sys.stdout.reconfigure(line_buffering=True)

from adress_feature_extractor import extract_nlp_features

ADRESS_DIR  = os.path.join("data", "adress")
TRANS_DIR   = os.path.join(ADRESS_DIR, "transcripts")
LABELS_PATH = os.path.join(ADRESS_DIR, "labels.csv")
MODEL_DIR   = "adress_models"
CHARTS_DIR  = "adress_charts"

os.makedirs(MODEL_DIR,  exist_ok=True)
os.makedirs(CHARTS_DIR, exist_ok=True)

print("[INFO] Scanning for transcript files...")
records = []

control_dir  = os.path.join(TRANS_DIR, "control")
dementia_dir = os.path.join(TRANS_DIR, "dementia")

if os.path.isdir(control_dir) and os.path.isdir(dementia_dir):
    print("[INFO] Detected Layout A: control/ and dementia/ subfolders")
    for fname in sorted(os.listdir(control_dir)):
        if fname.endswith((".txt", ".cha")):
            records.append({"id": os.path.splitext(fname)[0],
                            "filepath": os.path.join(control_dir, fname), "label": 0})
    for fname in sorted(os.listdir(dementia_dir)):
        if fname.endswith((".txt", ".cha")):
            records.append({"id": os.path.splitext(fname)[0],
                            "filepath": os.path.join(dementia_dir, fname), "label": 1})

elif os.path.isfile(LABELS_PATH):
    print("[INFO] Detected Layout B: flat transcripts/ folder with labels.csv")
    labels_df = pd.read_csv(LABELS_PATH)
    for _, row in labels_df.iterrows():
        for ext in [".txt", ".cha", ".TXT", ".CHA"]:
            fp = os.path.join(TRANS_DIR, str(row["id"]) + ext)
            if os.path.isfile(fp):
                records.append({"id": str(row["id"]), "filepath": fp,
                                "label": int(row["diagnosis"])})
                break
else:
    print("[ERROR] No transcript data found.")
    print("        Run: python create_demo_adress_data.py")
    sys.exit(1)

n_control  = sum(1 for r in records if r["label"] == 0)
n_dementia = sum(1 for r in records if r["label"] == 1)
print(f"[OK] Found {len(records)} transcripts: {n_control} control, {n_dementia} dementia\n")

if len(records) < 10:
    print("[ERROR] Need at least 10 transcripts.")
    sys.exit(1)

# --- Extract features ---
print("[INFO] Extracting NLP features...\n")
rows = []
n_failed = 0
n_ok = 0

for rec in records:
    features, error = extract_nlp_features(rec["filepath"])
    if error:
        print(f"  [SKIP] {rec['id']}: {error[:80]}")
        n_failed += 1
        continue
    row = {"id": rec["id"], "label": rec["label"]}
    row.update(features)
    rows.append(row)
    n_ok += 1
    print(f"  [OK]  {rec['id']}  label={rec['label']}  "
          f"words={int(features['word_count'])}  TTR={features['type_token_ratio']:.3f}  "
          f"fp={features['filled_pause_ratio']:.3f}")

print(f"\n[INFO] Done: {n_ok} succeeded, {n_failed} failed.")
if n_ok < 8:
    print("[ERROR] Too few valid transcripts.")
    sys.exit(1)

df = pd.DataFrame(rows)
feature_cols = [c for c in df.columns if c not in ("id", "label")]

n_missing = df[feature_cols].isnull().sum().sum()
if n_missing > 0:
    df[feature_cols] = df[feature_cols].fillna(df[feature_cols].median())
    print(f"[WARNING] Filled {n_missing} missing values with column median.")
else:
    print("[OK] No missing values.")

print(f"\n[INFO] Feature matrix: {df.shape[0]} samples × {len(feature_cols)} features")
print(f"[INFO] Features: {feature_cols}")
print("\n--- Label Distribution ---")
print(df["label"].value_counts().rename({0: "Control (0)", 1: "Dementia (1)"}))

df.to_csv(os.path.join(ADRESS_DIR, "extracted_features.csv"), index=False)
print(f"\n[OK] Feature CSV saved.")

X = df[feature_cols].values
y = df["label"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n[INFO] Split: {X_train.shape[0]} train, {X_test.shape[0]} test")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)
print("[OK] Scaling done.")

joblib.dump(X_train_scaled,  os.path.join(MODEL_DIR, "X_train.pkl"))
joblib.dump(X_test_scaled,   os.path.join(MODEL_DIR, "X_test.pkl"))
joblib.dump(y_train,         os.path.join(MODEL_DIR, "y_train.pkl"))
joblib.dump(y_test,          os.path.join(MODEL_DIR, "y_test.pkl"))
joblib.dump(scaler,          os.path.join(MODEL_DIR, "scaler.pkl"))
joblib.dump(feature_cols,    os.path.join(MODEL_DIR, "feature_names.pkl"))

print(f"[OK] Saved all files to adress_models/  ({X_train_scaled.shape})")
print("\n" + "=" * 60)
print("ADRESS PREPROCESSING COMPLETE! Run: a3_adress_train.py")
print("=" * 60)