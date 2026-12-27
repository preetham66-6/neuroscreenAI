# =============================================================================
# FILE: create_demo_adress_data.py
# PURPOSE: Generate a synthetic ADReSS-style dataset for testing the pipeline
#          BEFORE you obtain the real DementiaBank / ADReSS dataset.
#          Creates 50 transcript files + labels.csv
# REAL DATA: https://dementia.talkbank.org
# RUN ONCE:  python create_demo_adress_data.py
# =============================================================================

import os
import sys
import csv
import random

sys.stdout.reconfigure(line_buffering=True)
random.seed(42)

CONTROL_SENTENCES = [
    "A woman is washing dishes at the kitchen sink .",
    "The water is overflowing from the sink onto the floor .",
    "She does not appear to notice the water spilling .",
    "Two children are behind her attempting to steal cookies .",
    "A boy is standing on a stool reaching into the cookie jar .",
    "A girl is standing beside him asking for cookies .",
    "The stool appears to be tipping and the boy may fall .",
    "There is a window above the sink with curtains .",
    "Outside the window there is a garden with green trees .",
    "The kitchen looks like a typical suburban home .",
    "Several dishes and cups are visible on the counter .",
    "The woman is wearing an apron and appears focused on her task .",
    "The cookie jar is sitting on a high shelf in a cupboard .",
    "Sunlight is streaming through the window in the background .",
    "The children look happy and excited about the cookies .",
    "There are plates and cups drying on a rack next to the sink .",
    "The floor has a tile pattern and there is a mat near the sink .",
    "I notice the cabinets are open where the cookies are stored .",
    "The woman seems unaware of what the children are doing behind her .",
    "It is a busy domestic scene with multiple things happening at once .",
    "The refrigerator is visible on the right side of the picture .",
    "The children appear to be siblings based on their similar appearance .",
    "Overall the scene captures a typical afternoon in a family kitchen .",
]

DEMENTIA_SENTENCES = [
    "Um the uh the woman is washing the dishes .",
    "And uh the water is uh going over uh the sink .",
    "She um she does not see the water .",
    "Uh there is a boy uh on a stool uh getting cookies .",
    "And uh a girl um she wants uh the cookies too .",
    "The uh stool uh it is uh going to fall .",
    "Um there is a um a window .",
    "And uh outside um there are um trees .",
    "The uh kitchen um it is uh nice .",
    "She uh she is um washing uh washing the dishes .",
    "Um the uh the cookie jar is uh up there .",
    "The uh boy um he is reaching uh for it .",
    "And uh the um the girl too .",
    "Um the uh woman does not um notice uh them .",
    "Uh it is uh a kitchen um picture .",
    "Um there are uh things on the uh counter .",
    "Uh the uh water is um going everywhere .",
    "And uh the uh the stool is um tipping .",
    "Um I see uh the children um stealing cookies .",
    "And uh the um the mother um washing .",
]

DEMENTIA_FILLERS = [
    "um I do not know what it is called .",
    "uh and there is uh a thing um on the uh counter .",
    "um and uh something else over there .",
    "uh I cannot remember the word .",
    "um it is uh a um a kind of uh thing .",
    "uh and uh this um person is there too .",
    "um I see uh something uh something happening .",
]


def make_control_transcript(subject_id):
    n = random.randint(8, min(14, len(CONTROL_SENTENCES)))
    chosen = random.sample(CONTROL_SENTENCES, n)
    lines = []
    for sent in chosen:
        sent = sent.replace(".", " .")
        if random.random() < 0.15:
            extras = [
                "It is quite clear .", "Yes that is what I see .",
                "I think that is correct .", "Overall it is a lively scene .",
            ]
            lines.append(random.choice(extras))
        lines.append(sent.strip())
    return "\n".join(lines)


def make_dementia_transcript(subject_id):
    n_main   = random.randint(6, min(12, len(DEMENTIA_SENTENCES)))
    n_filler = random.randint(2, 4)
    chosen   = random.sample(DEMENTIA_SENTENCES, n_main)
    fillers  = random.choices(DEMENTIA_FILLERS, k=n_filler)
    all_lines = chosen + fillers
    random.shuffle(all_lines)
    lines = []
    for sent in all_lines:
        lines.append(sent.strip())
        if random.random() < 0.25:
            words = sent.split()
            if len(words) >= 4:
                lines.append("uh " + " ".join(words[-3:]))
    return "\n".join(lines)


BASE_DIR     = os.path.join("data", "adress")
CONTROL_DIR  = os.path.join(BASE_DIR, "transcripts", "control")
DEMENTIA_DIR = os.path.join(BASE_DIR, "transcripts", "dementia")
LABELS_PATH  = os.path.join(BASE_DIR, "labels.csv")

os.makedirs(CONTROL_DIR,  exist_ok=True)
os.makedirs(DEMENTIA_DIR, exist_ok=True)

print("[INFO] Creating synthetic ADReSS demo dataset...")
rows = []

print("[INFO] Generating 25 control transcripts...")
for i in range(1, 26):
    sid = f"ctrl_{i:03d}"
    text = make_control_transcript(sid)
    with open(os.path.join(CONTROL_DIR, f"{sid}.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    rows.append({"id": sid, "diagnosis": 0})
    print(f"     [OK] {sid}.txt  ({len(text.split())} words)")

print("\n[INFO] Generating 25 dementia transcripts...")
for i in range(1, 26):
    sid = f"dem_{i:03d}"
    text = make_dementia_transcript(sid)
    with open(os.path.join(DEMENTIA_DIR, f"{sid}.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    rows.append({"id": sid, "diagnosis": 1})
    print(f"     [OK] {sid}.txt  ({len(text.split())} words)")

print("\n[INFO] Writing labels.csv...")
with open(LABELS_PATH, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["id", "diagnosis"])
    writer.writeheader()
    writer.writerows(rows)

print(f"[OK] labels.csv written — {len(rows)} entries")
print("\n" + "=" * 60)
print("DEMO DATASET CREATED!")
print(f"  Control  : {CONTROL_DIR}/")
print(f"  Dementia : {DEMENTIA_DIR}/")
print(f"  Labels   : {LABELS_PATH}")
print("\nNOTE: Synthetic data only. Real data: https://dementia.talkbank.org")
print("Next step: python a2_adress_preprocess.py")
print("=" * 60)