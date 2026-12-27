# =============================================================================
# FILE: adress_feature_extractor.py
# PURPOSE: Extract 12 NLP features from a speech transcript for Alzheimer's
#          detection. Handles both plain-text transcripts and CHAT (.cha)
#          format used in DementiaBank / ADReSS dataset.
#
# INSTALL:  pip install nltk
# USAGE:    from adress_feature_extractor import extract_nlp_features
#           features, error = extract_nlp_features(text_or_path)
# =============================================================================

import re
import sys
import os
import nltk

def _download_nltk():
    packages = [
        "punkt", "punkt_tab",
        "averaged_perceptron_tagger", "averaged_perceptron_tagger_eng",
        "stopwords",
    ]
    for pkg in packages:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass

_download_nltk()

from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk import pos_tag

STOPWORDS = set(stopwords.words("english"))

NOUN_TAGS    = {"NN", "NNS", "NNP", "NNPS"}
PRONOUN_TAGS = {"PRP", "PRP$", "WP", "WP$"}
VERB_TAGS    = {"VB", "VBD", "VBG", "VBN", "VBP", "VBZ", "MD"}
FILLED_PAUSES = {"uh", "um", "er", "ah", "hmm", "hm", "uhh", "umm"}

PAUSE_RE = re.compile(
    r"\(\.\.\.\)|\(\.\.\)|\(\.\)|"
    r"\[pause\]|\[\.+\]|"
    r"(?<!\w)\.{2,}(?!\w)",
    re.IGNORECASE
)

CHAT_PAR_RE   = re.compile(r"^\*(?:PAR|S)\s*:\s*", re.IGNORECASE)
CHAT_INV_RE   = re.compile(r"^\*(?:INV|E|I)\s*:\s*", re.IGNORECASE)
CHAT_FP_RE    = re.compile(r"&-(\w+)")
CHAT_ANNOT_RE = re.compile(r"\[.*?\]|<[^>]*>")
CHAT_SPECIAL_RE = re.compile(r"[+\-:@%&_]+\w*|\d+_\d+")


def _is_chat_format(text: str) -> bool:
    return bool(re.search(r"^\*[A-Z]{2,3}\s*:", text, re.MULTILINE))


def _parse_chat(text: str):
    utterances = []
    filled_pause_cnt = 0
    unfilled_pause_cnt = 0

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if not CHAT_PAR_RE.match(line):
            continue
        line = CHAT_PAR_RE.sub("", line)
        fp_matches = CHAT_FP_RE.findall(line)
        for fp in fp_matches:
            if fp.lower() in FILLED_PAUSES:
                filled_pause_cnt += 1
        line = CHAT_FP_RE.sub(" ", line)
        pauses = PAUSE_RE.findall(line)
        unfilled_pause_cnt += len(pauses)
        line = PAUSE_RE.sub(" ", line)
        line = CHAT_ANNOT_RE.sub(" ", line)
        line = CHAT_SPECIAL_RE.sub(" ", line)
        line = re.sub(r"[.?!]+$", "", line).strip()
        if line:
            utterances.append(line)

    return utterances, filled_pause_cnt, unfilled_pause_cnt


def _parse_plain(text: str):
    utterances = []
    filled_pause_cnt = 0
    unfilled_pause_cnt = 0
    skip_re = re.compile(r"^(?:INV|INTERVIEWER|E|I)\s*:", re.IGNORECASE)

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if skip_re.match(line):
            continue
        line = re.sub(r"^(?:PAR|S|PARTICIPANT)\s*:\s*", "", line, flags=re.IGNORECASE)
        pauses = PAUSE_RE.findall(line)
        unfilled_pause_cnt += len(pauses)
        line = PAUSE_RE.sub(" ", line)
        tokens = word_tokenize(line.lower())
        for tok in tokens:
            if tok in FILLED_PAUSES:
                filled_pause_cnt += 1
        words = [w for w in tokens if w not in FILLED_PAUSES]
        cleaned = " ".join(words)
        if cleaned.strip():
            utterances.append(cleaned)

    return utterances, filled_pause_cnt, unfilled_pause_cnt


def _compute_pos_ratios(all_words: list):
    if not all_words:
        return 0.0, 0.0, 0.0
    try:
        tagged = pos_tag(all_words)
    except Exception:
        return 0.0, 0.0, 0.0
    n = len(tagged)
    noun_cnt    = sum(1 for _, t in tagged if t in NOUN_TAGS)
    pronoun_cnt = sum(1 for _, t in tagged if t in PRONOUN_TAGS)
    verb_cnt    = sum(1 for _, t in tagged if t in VERB_TAGS)
    return noun_cnt / n, pronoun_cnt / n, verb_cnt / n


def _type_token_ratio(words: list) -> float:
    n = len(words)
    if n == 0:
        return 0.0
    v = len(set(w.lower() for w in words))
    return v / (2 * n) ** 0.5


def _lexical_density(words: list) -> float:
    if not words:
        return 0.0
    content = [w for w in words if w.lower() not in STOPWORDS]
    return len(content) / len(words)


def _repetition_ratio(words: list) -> float:
    if len(words) < 2:
        return 0.0
    reps = sum(
        1 for i in range(1, len(words))
        if words[i].lower() == words[i - 1].lower()
    )
    return reps / len(words)


def extract_nlp_features(input_text_or_path: str):
    """
    Extract 12 NLP features from a speech transcript.
    Returns (dict, None) on success or (None, error_string) on failure.
    """
    if os.path.isfile(str(input_text_or_path)):
        try:
            with open(input_text_or_path, "r", encoding="utf-8", errors="replace") as f:
                text = f.read()
        except Exception as e:
            return None, f"Could not read file: {e}"
    else:
        text = str(input_text_or_path)

    if not text.strip():
        return None, "The transcript is empty. Please provide a non-empty text."

    if _is_chat_format(text):
        utterances, fp_count, up_count = _parse_chat(text)
    else:
        utterances, fp_count, up_count = _parse_plain(text)

    if not utterances:
        return None, (
            "No participant speech found in the transcript.\n"
            "For plain text: make sure the file contains speech lines.\n"
            "For CHAT format: participant lines must start with '*PAR:'."
        )

    all_words = []
    for utt in utterances:
        try:
            tokens = word_tokenize(utt)
        except Exception:
            tokens = utt.split()
        words = [t for t in tokens if t.isalpha()]
        all_words.extend(words)

    if len(all_words) < 10:
        return None, (
            f"Only {len(all_words)} words found after cleaning. "
            "Please provide at least 50 words of participant speech."
        )

    n_words  = len(all_words)
    n_sents  = len(utterances)
    mean_len = n_words / n_sents if n_sents > 0 else 0.0
    ttr      = _type_token_ratio(all_words)
    lex_den  = _lexical_density(all_words)
    fp_ratio = fp_count / (n_words + fp_count) if (n_words + fp_count) > 0 else 0.0
    rep_ratio = _repetition_ratio(all_words)
    noun_r, pron_r, verb_r = _compute_pos_ratios(all_words)
    nv_ratio = (noun_r * n_words) / ((verb_r * n_words) + 1)

    features = {
        "word_count"           : round(float(n_words),    3),
        "sentence_count"       : round(float(n_sents),    3),
        "mean_utterance_len"   : round(float(mean_len),   5),
        "type_token_ratio"     : round(float(ttr),        5),
        "lexical_density"      : round(float(lex_den),    5),
        "filled_pause_ratio"   : round(float(fp_ratio),   5),
        "unfilled_pause_count" : round(float(up_count),   3),
        "repetition_ratio"     : round(float(rep_ratio),  5),
        "noun_ratio"           : round(float(noun_r),     5),
        "pronoun_ratio"        : round(float(pron_r),     5),
        "verb_ratio"           : round(float(verb_r),     5),
        "noun_verb_ratio"      : round(float(nv_ratio),   5),
    }

    for name, val in features.items():
        if val != val or val == float("inf") or val == float("-inf"):
            return None, f"Feature '{name}' has an invalid value ({val})."

    return features, None


if __name__ == "__main__":
    if len(sys.argv) < 2:
        demo = """
        The woman is washing dishes at the sink and the water is overflowing .
        The boy is standing on a stool and reaching into the cookie jar .
        The girl is standing beside him and also wanting cookies .
        Outside the window I can see a garden with some trees .
        """
        print("[INFO] No file given — using built-in demo text.")
        feats, err = extract_nlp_features(demo)
    else:
        feats, err = extract_nlp_features(sys.argv[1])

    if err:
        print(f"\n[ERROR] {err}")
    else:
        print(f"\n--- 12 NLP Features Extracted ---")
        print(f"  {'Feature':<25} {'Value':>12}")
        print("  " + "-" * 40)
        for name, val in feats.items():
            print(f"  {name:<25} {val:>12.5f}")
        print("\n[OK] Feature extraction successful.")