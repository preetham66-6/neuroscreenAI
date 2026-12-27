# =============================================================================
# FILE: extract_features.py
# PURPOSE: Extract 16 voice features from a .wav file using Praat (Parselmouth).
#
# RULES THIS FILE FOLLOWS:
#   - Every number comes from the audio. No default values, no clamping.
#   - If anything fails, it returns a clear error instead of guessing.
#
# USAGE FROM CODE:
#   features, error = extract_features("voice.wav")
#
# USAGE FROM TERMINAL (compare several recordings side by side):
#   python extract_features.py a.wav b.wav
# =============================================================================

import sys
import numpy as np
import parselmouth
from parselmouth.praat import call

# The exact 16 feature names and order the model is trained on
FEATURE_NAMES = [
    "MDVP:Fo(Hz)", "MDVP:Fhi(Hz)", "MDVP:Flo(Hz)",
    "MDVP:Jitter(%)", "MDVP:Jitter(Abs)", "MDVP:RAP", "MDVP:PPQ", "Jitter:DDP",
    "MDVP:Shimmer", "MDVP:Shimmer(dB)", "Shimmer:APQ3", "Shimmer:APQ5",
    "MDVP:APQ", "Shimmer:DDA", "NHR", "HNR",
]


def extract_features(wav_path, f0_min=75, f0_max=500):
    """Returns (features_dict, None) on success or (None, error_message) on failure."""

    # ---- Load audio -------------------------------------------------------
    try:
        sound = parselmouth.Sound(wav_path)
    except Exception as e:
        return None, f"Could not load audio file: {e}"

    if sound.n_channels > 1:
        sound = sound.convert_to_mono()

    # ---- Quality checks ---------------------------------------------------
    if sound.duration < 2.0:
        return None, (f"Audio is only {sound.duration:.1f} s long. "
                      "Please record at least 2 seconds (3-5 s is best).")

    rms = float(np.sqrt(np.mean(np.asarray(sound.values) ** 2)))
    if rms < 0.005:
        return None, ("Recording is too quiet. Move closer to the microphone "
                      "or increase the input volume.")

    try:
        # ---- Pitch (Fo, Fhi, Flo) ----------------------------------------
        pitch = call(sound, "To Pitch", 0.0, f0_min, f0_max)
        fo  = call(pitch, "Get mean",    0, 0, "Hertz")
        fhi = call(pitch, "Get maximum", 0, 0, "Hertz", "Parabolic")
        flo = call(pitch, "Get minimum", 0, 0, "Hertz", "Parabolic")

        # ---- Individual vocal-fold pulses (needed for jitter/shimmer) ----
        pulses = call(sound, "To PointProcess (periodic, cc)", f0_min, f0_max)
        n_pulses = call(pulses, "Get number of points")
        if n_pulses < 20:
            return None, ("Could not detect a steady voice. Say a clear, "
                          "sustained 'aaah' in a quiet room.")

        # ---- Jitter (pitch irregularity) ---------------------------------
        # args: from, to, shortest period, longest period, max period factor
        jit = (0, 0, 0.0001, 0.02, 1.3)
        jitter_local = call(pulses, "Get jitter (local)", *jit)
        jitter_abs   = call(pulses, "Get jitter (local, absolute)", *jit)
        jitter_rap   = call(pulses, "Get jitter (rap)", *jit)
        jitter_ppq5  = call(pulses, "Get jitter (ppq5)", *jit)
        jitter_ddp   = call(pulses, "Get jitter (ddp)", *jit)

        # ---- Shimmer (loudness irregularity) -----------------------------
        shm = (0, 0, 0.0001, 0.02, 1.3, 1.6)
        pair = [sound, pulses]
        shimmer_local = call(pair, "Get shimmer (local)", *shm)
        shimmer_db    = call(pair, "Get shimmer (local_dB)", *shm)
        shimmer_apq3  = call(pair, "Get shimmer (apq3)", *shm)
        shimmer_apq5  = call(pair, "Get shimmer (apq5)", *shm)
        shimmer_apq11 = call(pair, "Get shimmer (apq11)", *shm)
        shimmer_dda   = call(pair, "Get shimmer (dda)", *shm)

        # ---- Harmonics-to-noise ratio ------------------------------------
        harmonicity = call(sound, "To Harmonicity (cc)", 0.01, f0_min, 0.1, 1.0)
        hnr = call(harmonicity, "Get mean", 0, 0)

        # NHR is derived from HNR (dB -> linear noise/harmonic ratio).
        # This is an approximation of the MDVP definition used in the dataset.
        nhr = 1.0 / (10 ** (hnr / 10.0))

    except Exception as e:
        return None, f"Praat could not analyse this recording: {e}"

    features = {
        "MDVP:Fo(Hz)": fo,
        "MDVP:Fhi(Hz)": fhi,
        "MDVP:Flo(Hz)": flo,
        "MDVP:Jitter(%)": jitter_local,      # stored as a fraction, as in the UCI CSV
        "MDVP:Jitter(Abs)": jitter_abs,
        "MDVP:RAP": jitter_rap,
        "MDVP:PPQ": jitter_ppq5,
        "Jitter:DDP": jitter_ddp,
        "MDVP:Shimmer": shimmer_local,
        "MDVP:Shimmer(dB)": shimmer_db,
        "Shimmer:APQ3": shimmer_apq3,
        "Shimmer:APQ5": shimmer_apq5,
        "MDVP:APQ": shimmer_apq11,
        "Shimmer:DDA": shimmer_dda,
        "NHR": nhr,
        "HNR": hnr,
    }

    # If Praat could not compute something it returns NaN. Never hide that.
    bad = [k for k, v in features.items() if v is None or not np.isfinite(v)]
    if bad:
        return None, ("Praat could not compute: " + ", ".join(bad) +
                      ". Try a longer, steadier, quieter recording.")

    return {k: round(float(v), 6) for k, v in features.items()}, None


# -----------------------------------------------------------------------------
# Terminal tool: python extract_features.py a.wav b.wav
# Prints the features of every file side by side so you can see they differ.
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    paths = sys.argv[1:]
    if not paths:
        print("Usage: python extract_features.py file1.wav [file2.wav ...]")
        sys.exit(0)

    results = []
    for p in paths:
        feats, err = extract_features(p)
        if err:
            print(f"[ERROR] {p}: {err}")
        results.append(feats)

    header = f"{'Feature':<20}" + "".join(f"{('file ' + str(i + 1)):>14}" for i in range(len(paths)))
    print("\n" + header)
    print("-" * len(header))
    for name in FEATURE_NAMES:
        row = f"{name:<20}"
        for r in results:
            row += f"{r[name]:>14.5f}" if r else f"{'--':>14}"
        print(row)
