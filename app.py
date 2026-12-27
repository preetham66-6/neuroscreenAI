# =============================================================================
# FILE: app.py
# PURPOSE: NeuroScreen AI — Streamlit app with two disease-detection tabs.
#
#   Tab 1 — Parkinson's Detection
#            Input: 16 voice measurements (manual / CSV / WAV audio)
#            Model: SVM trained on UCI Parkinson's voice dataset
#            Extractor: Praat / Parselmouth
#
#   Tab 2 — Alzheimer's Detection
#            Input: Speech transcript (paste text / upload .txt or .cha)
#            Model: Best model trained on ADReSS NLP features
#            Extractor: NLTK-based NLP feature pipeline
#
# HOW TO RUN: python -m streamlit run app.py
# =============================================================================

import os
import sys
import tempfile
import joblib
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import shap

matplotlib.use("Agg")

import streamlit as st

# Parkinson's extractor (Parselmouth / Praat)
from extract_features import extract_features as extract_parkinsons_features

# Alzheimer's extractor (NLTK NLP)
from adress_feature_extractor import extract_nlp_features as extract_adress_features


# =============================================================================
# SECTION 1: Page Configuration
# =============================================================================

st.set_page_config(
    page_title="NeuroScreen AI",
    page_icon="🧠",
    layout="wide"
)


# =============================================================================
# SECTION 2: Session State Initialisation
# =============================================================================

# Parkinson's WAV extraction state
if "pk_wav_features"  not in st.session_state: st.session_state.pk_wav_features  = None
if "pk_wav_error"     not in st.session_state: st.session_state.pk_wav_error      = None
if "pk_wav_filename"  not in st.session_state: st.session_state.pk_wav_filename   = None

# Alzheimer's transcript extraction state
if "adress_features"  not in st.session_state: st.session_state.adress_features   = None
if "adress_error"     not in st.session_state: st.session_state.adress_error       = None
if "adress_src_name"  not in st.session_state: st.session_state.adress_src_name   = None


# =============================================================================
# SECTION 3: Load Parkinson's Model Files
# =============================================================================

@st.cache_resource
def load_parkinsons_models():
    base = os.path.dirname(os.path.abspath(__file__))
    m    = joblib.load(os.path.join(base, "models",        "final_model.pkl"))
    sc   = joblib.load(os.path.join(base, "models",        "final_scaler.pkl"))
    fn   = joblib.load(os.path.join(base, "models",        "final_features.pkl"))
    ex   = joblib.load(os.path.join(base, "models",        "shap_explainer.pkl"))
    with open(os.path.join(base, "models", "final_model_name.txt")) as f:
        mn = f.read().strip()
    return m, sc, fn, ex, mn

try:
    pk_model, pk_scaler, pk_features, pk_explainer, pk_model_name = load_parkinsons_models()
    pk_loaded = True
except Exception as e:
    pk_loaded = False
    pk_load_error = str(e)


# =============================================================================
# SECTION 4: Load Alzheimer's Model Files
# =============================================================================

@st.cache_resource
def load_adress_models():
    base = os.path.dirname(os.path.abspath(__file__))
    m    = joblib.load(os.path.join(base, "adress_models", "final_model.pkl"))
    sc   = joblib.load(os.path.join(base, "adress_models", "final_scaler.pkl"))
    fn   = joblib.load(os.path.join(base, "adress_models", "final_features.pkl"))
    ex   = joblib.load(os.path.join(base, "adress_models", "shap_explainer.pkl"))
    with open(os.path.join(base, "adress_models", "final_model_name.txt")) as f:
        mn = f.read().strip()
    return m, sc, fn, ex, mn

try:
    ad_model, ad_scaler, ad_features, ad_explainer, ad_model_name = load_adress_models()
    ad_loaded = True
except Exception as e:
    ad_loaded = False
    ad_load_error = str(e)


# =============================================================================
# SECTION 5: Title
# =============================================================================

st.title("🧠 NeuroScreen AI")
st.markdown(
    "Early detection of **Parkinson's Disease** and **Alzheimer's Disease** "
    "using voice and speech analysis.  \n"
    "> **Disclaimer:** Academic / research use only. Not a substitute for medical diagnosis."
)
st.markdown("---")


# =============================================================================
# SECTION 6: Disease Tabs
# =============================================================================

tab_pk, tab_ad = st.tabs(["🎙️ Parkinson's Detection", "💬 Alzheimer's Detection"])


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                        TAB 1 — PARKINSON'S                               ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

with tab_pk:

    # -------------------------------------------------------------------------
    # Sidebar content
    # -------------------------------------------------------------------------
    with st.sidebar:
        st.header("🎙️ Parkinson's Tab")
        if pk_loaded:
            st.markdown(f"""
**Model:** {pk_model_name}
**Features:** {len(pk_features)} voice measurements
**Extractor:** Praat / Parselmouth
            """)
        st.markdown("---")
        st.header("Recording Tips (WAV)")
        st.markdown("""
- Say **"aaah"** clearly for **3-5 seconds**
- Record in a **quiet room**
- **Mono, 22050 Hz** WAV format
- Minimum **2 seconds** required
        """)
        st.markdown("---")
        st.header("💬 Alzheimer's Tab")
        if ad_loaded:
            st.markdown(f"""
**Model:** {ad_model_name}
**Features:** {len(ad_features)} NLP measurements
**Extractor:** NLTK
            """)

    # -------------------------------------------------------------------------
    # Pipeline not ready
    # -------------------------------------------------------------------------
    if not pk_loaded:
        st.error("Parkinson's model files not found:")
        st.code(pk_load_error)
        st.markdown("""
        Run the Parkinson's pipeline first:
        ```
        python 2_preprocess.py
        python 3_train_models.py
        python 4_evaluate.py
        python 5_shap_explain.py
        python 6_save_model.py
        ```
        """)
        st.stop()

    # -------------------------------------------------------------------------
    st.header("Step 1 — Provide Voice Input")

    pk_input_method = st.radio(
        "Choose input method:",
        ["Enter values manually", "Upload a CSV file", "Upload a WAV audio file"],
        horizontal=True,
        key="pk_input_radio"
    )
    st.markdown("---")

    # --- Default values (real Parkinson's patient from UCI dataset) ---
    pk_default = {
        "MDVP:Fo(Hz)"      : 119.992,
        "MDVP:Fhi(Hz)"     : 157.302,
        "MDVP:Flo(Hz)"     : 74.997,
        "MDVP:Jitter(%)"   : 0.00784,
        "MDVP:Jitter(Abs)" : 0.00007,
        "MDVP:RAP"         : 0.00370,
        "MDVP:PPQ"         : 0.00554,
        "Jitter:DDP"       : 0.01109,
        "MDVP:Shimmer"     : 0.04374,
        "MDVP:Shimmer(dB)" : 0.42600,
        "Shimmer:APQ3"     : 0.02182,
        "Shimmer:APQ5"     : 0.03130,
        "MDVP:APQ"         : 0.02971,
        "Shimmer:DDA"      : 0.06545,
        "NHR"              : 0.02211,
        "HNR"              : 21.033,
    }

    pk_user_input   = {}
    pk_input_ready  = False
    pk_source_audio = False

    # --- Manual entry ---
    if pk_input_method == "Enter values manually":
        st.subheader(f"Enter the {len(pk_features)} voice measurements:")
        st.caption("Default values are from a real Parkinson's patient in the UCI dataset.")
        groups = [pk_features[i:i+3] for i in range(0, len(pk_features), 3)]
        for group in groups:
            cols = st.columns(3)
            for col, feat in zip(cols, group):
                with col:
                    pk_user_input[feat] = st.number_input(
                        label=feat,
                        value=float(pk_default.get(feat, 0.0)),
                        format="%.5f",
                        key=f"pk_manual_{feat}"
                    )
        pk_input_ready = True

    # --- CSV upload ---
    elif pk_input_method == "Upload a CSV file":
        st.subheader("Upload a CSV with 16 voice feature columns:")
        st.code(", ".join(pk_features))
        pk_csv = st.file_uploader("Choose a CSV file", type=["csv"], key="pk_csv")
        if pk_csv:
            try:
                csv_df       = pd.read_csv(pk_csv)
                missing_cols = [f for f in pk_features if f not in csv_df.columns]
                if missing_cols:
                    st.error(f"Missing columns: {missing_cols}")
                else:
                    for feat in pk_features:
                        pk_user_input[feat] = float(csv_df[feat].iloc[0])
                    st.success("CSV loaded!")
                    st.dataframe(csv_df[pk_features].head(1), use_container_width=True)
                    pk_input_ready = True
            except Exception as e:
                st.error(f"Error reading CSV: {e}")
        else:
            st.info("Upload a CSV file to continue.")

    # --- WAV upload ---
    else:
        st.subheader("Upload a WAV voice recording:")
        st.info(
            "Say **'aaah'** clearly for **3-5 seconds** in a quiet room. "
            "File must be **.wav**, at least **2 seconds** long."
        )
        pk_wav = st.file_uploader("Choose a .wav file", type=["wav"], key="pk_wav")

        if pk_wav:
            if pk_wav.name != st.session_state.pk_wav_filename:
                st.session_state.pk_wav_filename = pk_wav.name
                st.session_state.pk_wav_features = None
                st.session_state.pk_wav_error    = None

                with st.spinner("Extracting features with Praat (Parselmouth)..."):
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                        tmp.write(pk_wav.getvalue())
                        tmp_path = tmp.name

                    feats, err = extract_parkinsons_features(tmp_path)
                    try: os.remove(tmp_path)
                    except: pass

                st.session_state.pk_wav_features = feats
                st.session_state.pk_wav_error    = err

            st.audio(pk_wav, format="audio/wav")

            if st.session_state.pk_wav_error:
                st.error("Extraction failed:")
                st.warning(st.session_state.pk_wav_error)
                st.markdown("""
                **Fixes:** Say 'aaah' for 3+ seconds · Quiet room · Check microphone ·
                Use a real .wav file (not renamed .mp3)
                """)

            elif st.session_state.pk_wav_features:
                st.success(f"✅ All {len(st.session_state.pk_wav_features)} features extracted!")

                feat_df = pd.DataFrame(
                    [(k, f"{v:.5f}") for k, v in st.session_state.pk_wav_features.items()],
                    columns=["Feature", "Value"]
                )
                half = len(feat_df) // 2
                c1, c2 = st.columns(2)
                with c1: st.dataframe(feat_df.iloc[:half].reset_index(drop=True),
                                      use_container_width=True, hide_index=True)
                with c2: st.dataframe(feat_df.iloc[half:].reset_index(drop=True),
                                      use_container_width=True, hide_index=True)

                pk_user_input   = st.session_state.pk_wav_features
                pk_source_audio = True
                pk_input_ready  = True
        else:
            st.session_state.pk_wav_features = None
            st.session_state.pk_wav_error    = None
            st.session_state.pk_wav_filename = None
            st.info("Upload a .wav file to continue.")

    # -------------------------------------------------------------------------
    # Predict Button
    # -------------------------------------------------------------------------
    st.markdown("---")
    st.header("Step 2 — Get Prediction")

    pk_should_predict = False
    if pk_input_ready:
        btn = "🔍 Predict from Audio" if pk_source_audio else "🔍 Predict"
        if st.button(btn, type="primary", use_container_width=True, key="pk_predict_btn"):
            pk_should_predict = True
    else:
        st.info("Provide voice input above, then click Predict.")

    # -------------------------------------------------------------------------
    # Prediction Result
    # -------------------------------------------------------------------------
    if pk_should_predict:
        try:
            arr        = np.array([[pk_user_input[f] for f in pk_features]])
            scaled     = pk_scaler.transform(arr)
            pred       = pk_model.predict(scaled)[0]
            probs      = pk_model.predict_proba(scaled)[0]
            conf       = probs[pred] * 100
            healthy_p  = probs[0] * 100
            pk_p       = probs[1] * 100

            st.markdown("---")
            st.header("Result")

            if pred == 1:
                st.error("⚠️ AT RISK — Signs of Parkinson's Disease Detected")
                label = "Parkinson's Disease"
            else:
                st.success("✅ HEALTHY — No Signs of Parkinson's Detected")
                label = "Healthy"

            c1, c2, c3 = st.columns(3)
            with c1: st.metric("Prediction", label)
            with c2: st.metric("Confidence", f"{conf:.1f}%")
            with c3: st.metric("Model",      pk_model_name)

            st.markdown("**Parkinson's Risk:**")
            st.progress(int(pk_p))
            st.caption(f"Healthy: {healthy_p:.1f}%   |   Parkinson's: {pk_p:.1f}%")

            # SHAP
            st.markdown("---")
            st.subheader("Why this prediction? (SHAP Feature Impact)")
            st.caption("🔴 Red = pushes toward Parkinson's   🟢 Green = pushes toward Healthy")
            try:
                sv = np.array(pk_explainer.shap_values(scaled))
                if sv.ndim == 3:
                    sv_1d = sv[1][0] if sv.shape[0] == 2 else sv[0, :, 1]
                elif sv.ndim == 2:
                    sv_1d = sv[0]
                else:
                    sv_1d = sv.flatten()
                sv_1d  = [float(v) for v in sv_1d]
                pairs  = sorted(zip(pk_features, sv_1d), key=lambda x: abs(x[1]), reverse=True)
                feats_ = [p[0] for p in pairs][::-1]
                vals_  = [p[1] for p in pairs][::-1]
                colors = ["#FF4B4B" if v > 0 else "#21C55D" for v in vals_]
                fig, ax = plt.subplots(figsize=(9, 6))
                bars = ax.barh(feats_, vals_, color=colors, edgecolor="white")
                for bar, val in zip(bars, vals_):
                    ax.text(bar.get_width() + (0.001 if val >= 0 else -0.001),
                            bar.get_y() + bar.get_height() / 2,
                            f"{val:+.4f}", va="center",
                            ha="left" if val >= 0 else "right", fontsize=8)
                ax.axvline(x=0, color="black", linewidth=0.8)
                ax.set_xlabel("SHAP Value")
                ax.set_title("Feature Impact on This Parkinson's Prediction")
                ax.grid(axis="x", alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig)
                plt.close()
            except Exception as se:
                st.warning(f"SHAP chart unavailable: {se}")

            with st.expander("View all 16 input values"):
                st.dataframe(
                    pd.DataFrame(list(pk_user_input.items()), columns=["Feature", "Value"]),
                    use_container_width=True, hide_index=True
                )

        except KeyError as ke:
            st.error(f"Feature mismatch: {ke}. Re-run the pipeline and restart the app.")
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.code(str(e))


# ╔═══════════════════════════════════════════════════════════════════════════╗
# ║                        TAB 2 — ALZHEIMER'S                               ║
# ╚═══════════════════════════════════════════════════════════════════════════╝

with tab_ad:

    # -------------------------------------------------------------------------
    # Pipeline not ready
    # -------------------------------------------------------------------------
    if not ad_loaded:
        st.error("Alzheimer's model files not found.")
        st.code(ad_load_error)
        st.markdown("""
        Run the ADReSS pipeline first:
        ```
        pip install nltk
        python create_demo_adress_data.py
        python a2_adress_preprocess.py
        python a3_adress_train.py
        python a4_adress_evaluate.py
        python a5_adress_shap.py
        python a6_adress_save.py
        ```
        Then restart: `python -m streamlit run app.py`

        **For real data:** https://dementia.talkbank.org
        Place transcripts in `data/adress/transcripts/control/` and `.../dementia/`
        """)

    else:
        st.subheader("Alzheimer's Disease Detection from Speech Transcripts")
        st.markdown(f"""
        This tab analyses **speech transcripts** to detect signs of Alzheimer's Disease.
        It uses **{len(ad_features)} NLP features** extracted from the participant's words:
        pause frequency, vocabulary richness, sentence complexity, and grammatical patterns.

        > **Model:** {ad_model_name} trained on ADReSS-style NLP features
        """)

        col_info1, col_info2 = st.columns(2)
        with col_info1:
            st.info("""
            **What to provide:**
            A speech transcript of someone describing a picture or telling a story.
            The classic task is the **Cookie Theft picture description** (DementiaBank).
            """)
        with col_info2:
            st.warning("""
            **For research accuracy:**
            Use the real ADReSS / DementiaBank dataset.
            The demo model is trained on synthetic data for testing only.
            """)

        st.markdown("---")
        st.header("Step 1 — Provide Speech Transcript")

        ad_input_method = st.radio(
            "Choose input method:",
            ["Paste transcript text", "Upload a transcript file (.txt / .cha)"],
            horizontal=True,
            key="ad_input_radio"
        )
        st.markdown("---")

        ad_text_to_process = None

        # --- Text paste ---
        if ad_input_method == "Paste transcript text":
            st.subheader("Paste the speech transcript:")

            demo_control = (
                "The woman is washing the dishes at the sink .\n"
                "The water is overflowing onto the floor but she does not notice .\n"
                "In the background two children are stealing cookies from a jar .\n"
                "The boy is standing on a stool reaching up to the shelf .\n"
                "The girl is standing next to him and reaching for cookies too .\n"
                "The stool looks like it is about to tip over .\n"
                "Outside the window I can see a garden with green trees and grass .\n"
                "There are dishes and cups on the counter near the sink ."
            )

            demo_dementia = (
                "Um the uh the woman is washing the uh dishes .\n"
                "And uh the water is uh going over uh the sink .\n"
                "She um she does not see uh the water .\n"
                "Uh there is a boy uh on a stool uh getting uh cookies .\n"
                "And um the uh girl too uh she wants uh the cookies .\n"
                "The uh stool uh it is uh going to fall I think .\n"
                "Um there is a window uh uh and outside um trees .\n"
                "She uh she is washing um washing the dishes again ."
            )

            demo_choice = st.radio(
                "Load a demo transcript to try:",
                ["(blank — I will type my own)", "Demo: Healthy control", "Demo: Alzheimer's patient"],
                horizontal=True,
                key="ad_demo_choice"
            )

            if demo_choice == "Demo: Healthy control":
                init_text = demo_control
            elif demo_choice == "Demo: Alzheimer's patient":
                init_text = demo_dementia
            else:
                init_text = ""

            transcript_text = st.text_area(
                "Speech transcript:",
                value=init_text,
                height=220,
                placeholder=(
                    "Paste the participant's speech here.\n"
                    "Each line = one sentence or utterance.\n"
                    "Start lines with 'PAR:' or 'INV:' to mark speaker, or leave plain.\n\n"
                    "Example:\n"
                    "The woman is washing dishes while the water overflows .\n"
                    "Two children are stealing cookies from the jar ."
                ),
                key="ad_text_area"
            )

            if transcript_text.strip():
                ad_text_to_process = transcript_text

        # --- File upload ---
        else:
            st.subheader("Upload a transcript file:")
            st.caption(
                "Supported: plain .txt (one utterance per line) or "
                "CHAT .cha format from DementiaBank. "
                "Participant lines should start with 'PAR:' or '*PAR:'."
            )
            ad_file = st.file_uploader(
                "Choose a transcript file",
                type=["txt", "cha", "TXT", "CHA"],
                key="ad_file_upload"
            )
            if ad_file:
                try:
                    file_text = ad_file.read().decode("utf-8", errors="replace")
                    ad_text_to_process = file_text
                    st.success(f"File loaded: {ad_file.name}  ({len(file_text.split())} words total)")
                    with st.expander("Preview transcript"):
                        st.text(file_text[:1500] + ("..." if len(file_text) > 1500 else ""))
                except Exception as e:
                    st.error(f"Could not read file: {e}")
            else:
                st.info("Upload a transcript file to continue.")

        # -------------------------------------------------------------------------
        # Extract NLP Features
        # -------------------------------------------------------------------------

        ad_input_ready = False
        ad_user_input  = {}

        if ad_text_to_process:
            text_hash = str(hash(ad_text_to_process))

            if text_hash != st.session_state.adress_src_name:
                st.session_state.adress_src_name = text_hash
                st.session_state.adress_features = None
                st.session_state.adress_error    = None

                with st.spinner("Extracting NLP features from transcript..."):
                    feats, err = extract_adress_features(ad_text_to_process)
                    st.session_state.adress_features = feats
                    st.session_state.adress_error    = err

            if st.session_state.adress_error:
                st.error("Feature extraction failed:")
                st.warning(st.session_state.adress_error)
                st.markdown("""
                **Fixes:**
                - Provide at least **50 words** of participant speech
                - Make sure lines contain actual words (not just punctuation)
                - For CHAT format: participant lines must start with `*PAR:`
                """)

            elif st.session_state.adress_features:
                feats = st.session_state.adress_features
                st.success(f"✅ Extracted {len(feats)} NLP features successfully!")

                st.markdown("#### Extracted NLP Feature Values")
                st.caption(
                    "These features capture pause frequency, vocabulary richness, "
                    "sentence complexity, and grammatical patterns."
                )

                feat_df = pd.DataFrame(
                    [(k, f"{v:.5f}") for k, v in feats.items()],
                    columns=["NLP Feature", "Value"]
                )

                descriptions = {
                    "word_count"           : "Total words spoken",
                    "sentence_count"       : "Number of utterances",
                    "mean_utterance_len"   : "Avg words per sentence",
                    "type_token_ratio"     : "Vocabulary richness (high = varied)",
                    "lexical_density"      : "Content words / total words",
                    "filled_pause_ratio"   : "Uh/um/er rate (high = more pauses)",
                    "unfilled_pause_count" : "Silent pause markers count",
                    "repetition_ratio"     : "Word repetition rate (high = more repeats)",
                    "noun_ratio"           : "Nouns / total words",
                    "pronoun_ratio"        : "Pronouns / total words",
                    "verb_ratio"           : "Verbs / total words",
                    "noun_verb_ratio"      : "Noun-to-verb ratio (low = less specific)",
                }

                feat_df["Description"] = feat_df["NLP Feature"].map(descriptions)
                st.dataframe(feat_df, use_container_width=True, hide_index=True)

                ad_user_input  = feats
                ad_input_ready = True

        # -------------------------------------------------------------------------
        # Predict Button
        # -------------------------------------------------------------------------
        st.markdown("---")
        st.header("Step 2 — Get Prediction")

        ad_should_predict = False
        if ad_input_ready:
            if st.button("🔍 Predict Alzheimer's Risk",
                         type="primary", use_container_width=True,
                         key="ad_predict_btn"):
                ad_should_predict = True
        else:
            st.info("Provide a transcript above, then click Predict.")

        # -------------------------------------------------------------------------
        # Prediction Result
        # -------------------------------------------------------------------------
        if ad_should_predict:
            try:
                arr       = np.array([[ad_user_input[f] for f in ad_features]])
                scaled    = ad_scaler.transform(arr)
                pred      = ad_model.predict(scaled)[0]
                probs     = ad_model.predict_proba(scaled)[0]
                conf      = probs[pred] * 100
                control_p = probs[0] * 100
                ad_p      = probs[1] * 100

                st.markdown("---")
                st.header("Result")

                if pred == 1:
                    st.error("⚠️ AT RISK — Linguistic Markers of Alzheimer's Detected")
                    label = "Alzheimer's Risk"
                else:
                    st.success("✅ CONTROL — No Significant Alzheimer's Markers Detected")
                    label = "Healthy Control"

                c1, c2, c3 = st.columns(3)
                with c1: st.metric("Prediction", label)
                with c2: st.metric("Confidence", f"{conf:.1f}%")
                with c3: st.metric("Model",      ad_model_name)

                st.markdown("**Alzheimer's Risk Probability:**")
                st.progress(int(ad_p))
                st.caption(f"Control: {control_p:.1f}%   |   Alzheimer's: {ad_p:.1f}%")

                # Key NLP indicators
                st.markdown("---")
                st.subheader("Key Linguistic Indicators")
                i1, i2, i3, i4 = st.columns(4)
                with i1: st.metric(
                    "Vocabulary Richness",
                    f"{ad_user_input['type_token_ratio']:.3f}",
                    help="Higher = more varied vocabulary (healthy sign)"
                )
                with i2: st.metric(
                    "Filled Pause Rate",
                    f"{ad_user_input['filled_pause_ratio']:.3f}",
                    help="Higher = more uh/um (possible AD sign)"
                )
                with i3: st.metric(
                    "Avg Sentence Length",
                    f"{ad_user_input['mean_utterance_len']:.1f} words",
                    help="Shorter sentences may indicate AD"
                )
                with i4: st.metric(
                    "Repetition Rate",
                    f"{ad_user_input['repetition_ratio']:.3f}",
                    help="Higher = more word repetitions (possible AD sign)"
                )

                # SHAP
                st.markdown("---")
                st.subheader("Why this prediction? (SHAP Feature Impact)")
                st.caption("🟣 Bars show how much each NLP feature pushed the prediction toward Dementia or Control")
                try:
                    sv = np.array(ad_explainer.shap_values(scaled))
                    if sv.ndim == 3:
                        sv_1d = sv[1][0] if sv.shape[0] == 2 else sv[0, :, 1]
                    elif sv.ndim == 2:
                        sv_1d = sv[0]
                    else:
                        sv_1d = sv.flatten()
                    sv_1d  = [float(v) for v in sv_1d]
                    pairs  = sorted(zip(ad_features, sv_1d), key=lambda x: abs(x[1]), reverse=True)
                    feats_ = [p[0] for p in pairs][::-1]
                    vals_  = [p[1] for p in pairs][::-1]
                    colors = ["#9b59b6" if v > 0 else "#2ecc71" for v in vals_]

                    fig, ax = plt.subplots(figsize=(9, 6))
                    bars = ax.barh(feats_, vals_, color=colors, edgecolor="white")
                    for bar, val in zip(bars, vals_):
                        ax.text(bar.get_width() + (0.0005 if val >= 0 else -0.0005),
                                bar.get_y() + bar.get_height() / 2,
                                f"{val:+.4f}", va="center",
                                ha="left" if val >= 0 else "right", fontsize=8)
                    ax.axvline(x=0, color="black", linewidth=0.8)
                    ax.set_xlabel("SHAP Value  (Purple = toward Dementia, Green = toward Control)")
                    ax.set_title("NLP Feature Impact on This Alzheimer's Prediction")
                    ax.grid(axis="x", alpha=0.3)
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close()
                except Exception as se:
                    st.warning(f"SHAP chart unavailable: {se}")

                with st.expander("View all extracted NLP features"):
                    st.dataframe(
                        pd.DataFrame(list(ad_user_input.items()), columns=["NLP Feature", "Value"]),
                        use_container_width=True, hide_index=True
                    )

                with st.expander("ℹ️ What do these values mean? (Reference ranges from literature)"):
                    st.markdown("""
                    | Feature | Healthy Control | Alzheimer's Patient |
                    |---|---|---|
                    | Type-Token Ratio (vocabulary richness) | 0.60 – 0.80 | 0.40 – 0.60 |
                    | Filled Pause Ratio (uh/um rate) | < 0.03 | > 0.07 |
                    | Mean Utterance Length | 10 – 18 words | 5 – 10 words |
                    | Repetition Ratio | < 0.02 | > 0.05 |
                    | Lexical Density | 0.50 – 0.65 | 0.35 – 0.50 |
                    | Noun-to-Verb Ratio | > 2.0 | < 1.5 |

                    > These are approximate population ranges. Individual variation is high.
                    > Always consult a qualified clinician for any diagnosis.
                    """)

            except KeyError as ke:
                st.error(f"Feature mismatch: {ke}. Re-run the pipeline and restart the app.")
            except Exception as e:
                st.error(f"Prediction failed: {e}")
                st.code(str(e))


# =============================================================================
# FOOTER
# =============================================================================

st.markdown("---")
st.caption(
    "NeuroScreen AI  |  B.E./B.Tech Final Year Project  |  "
    "Parkinson's: UCI Voice Dataset · Alzheimer's: ADReSS / DementiaBank  |  "
    "For academic use only."
)
