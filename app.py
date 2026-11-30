import json
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from preprocess import DEFAULT_CONFIG, clean_with_config

MODELS_DIR = Path(__file__).parent / "models"
# Tolerate an extra folder level from unzipping (models/IS2_models/... or models/models/...)
if MODELS_DIR.exists() and not any((p / "config.json").exists() for p in MODELS_DIR.iterdir() if p.is_dir()):
    nested = [p for p in MODELS_DIR.iterdir() if p.is_dir() and any((q / "config.json").exists() for q in p.iterdir() if q.is_dir())]
    if nested:
        MODELS_DIR = nested[0]
MAX_LEN = 128
DISPLAY_NAMES = {"roberta-tagalog": "RoBERTa-Tagalog (main)", "mbert": "Multilingual BERT (comparison)"}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

EXAMPLES = {
    "Neutral (Taglish)": "Sana maging maayos at mapayapa ang eleksyon ngayong taon, vote wisely tayo!",
    "Insulting supporters": "Ang bobo talaga ng mga supporters niya, mga walang utak!",
    "Congratulatory": "Congrats sa nanalo, let us move forward as one nation.",
    "Attack on a candidate": "Magnanakaw at sinungaling yang kandidato na yan, dapat ikulong!",
}

st.set_page_config(page_title="Taglish Hate Speech Detector", page_icon="🛡️", layout="wide")


# ---------- model loading ----------
def available_models():
    if not MODELS_DIR.exists():
        return []
    return sorted(p.name for p in MODELS_DIR.iterdir() if (p / "config.json").exists())


@st.cache_resource(show_spinner="Loading model…")
def load_model(name):
    path = MODELS_DIR / name
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).float().to(DEVICE).eval()
    cfg_file = path / "preprocess_config.json"
    cfg = json.loads(cfg_file.read_text()) if cfg_file.exists() else DEFAULT_CONFIG
    return tok, model, cfg


@st.cache_data
def load_metrics():
    f = MODELS_DIR / "metrics.json"
    return json.loads(f.read_text()) if f.exists() else None


@torch.no_grad()
def predict(name, texts, batch_size=32):
    """Returns list of P(hate) for each raw text."""
    tok, model, cfg = load_model(name)
    cleaned = [clean_with_config(t, cfg) for t in texts]
    probs = []
    for i in range(0, len(cleaned), batch_size):
        enc = tok(cleaned[i:i + batch_size], truncation=True, max_length=MAX_LEN,
                  padding=True, return_tensors="pt").to(DEVICE)
        probs += torch.softmax(model(**enc).logits, dim=1)[:, 1].tolist()
    return probs


def label_name(name):
    return DISPLAY_NAMES.get(name, name)


# ---------- sidebar ----------
models = available_models()
metrics = load_metrics()

with st.sidebar:
    st.title("🛡️ Settings")
    if not models:
        st.error(f"No models found in `{MODELS_DIR}`.\n\nUnzip `IS2_models.zip` from Colab into that folder.")
        st.stop()
    default = metrics["best_model"] if metrics and metrics.get("best_model") in models else models[0]
    model_name = st.selectbox("Model", models, index=models.index(default), format_func=label_name)
    compare = st.checkbox("Compare with other model", value=len(models) > 1, disabled=len(models) < 2)
    threshold = st.slider("Hate threshold", 0.05, 0.95, 0.50, 0.05,
                          help="Flag a post as hate when P(hate) ≥ threshold. Lower = catch more hate, more false alarms.")
    st.caption(f"Running on **{DEVICE.upper()}**" + (f" · {torch.cuda.get_device_name(0)}" if DEVICE == "cuda" else ""))
    if metrics and model_name in metrics["models"]:
        m = metrics["models"][model_name]
        st.markdown("**Test-set performance**")
        c1, c2 = st.columns(2)
        c1.metric("Macro-F1", f"{m['f1_macro']:.3f}")
        c2.metric("Accuracy", f"{m['accuracy']:.3f}")

# ---------- main ----------
st.title("Taglish Hate Speech Detector")
st.caption("Classifies Filipino / Taglish social media posts as **hate** or **non-hate** speech · "
           "fine-tuned RoBERTa-Tagalog vs Multilingual BERT")

tab_single, tab_perf, tab_about = st.tabs(["🔎 Analyze a post", "📊 Model performance", "ℹ️ About"])


def model_input(name, text):
    return clean_with_config(text, load_model(name)[2])


def result_card(name, p_hate, ms, col):
    is_hate = p_hate >= threshold
    with col:
        st.markdown(f"##### {label_name(name)}")
        if is_hate:
            st.error(f"### 🚩 HATE SPEECH\nConfidence: **{p_hate:.1%}**")
        else:
            st.success(f"### ✅ NON-HATE\nConfidence: **{1 - p_hate:.1%}**")
        st.progress(p_hate, text=f"P(hate) = {p_hate:.3f}")
        st.caption(f"Model input: `{model_input(name, st.session_state.post) or '(empty)'}` · {ms:.0f} ms")


with tab_single:
    if "post" not in st.session_state:
        st.session_state.post = ""
    st.write("Try an example:")
    ex_cols = st.columns(len(EXAMPLES))
    for col, (lbl, txt) in zip(ex_cols, EXAMPLES.items()):
        if col.button(lbl, width="stretch"):
            st.session_state.post = txt

    post = st.text_area("Type or paste a post", key="post", height=120,
                        placeholder="e.g. Grabe naman yung mga comments dito…")
    if st.button("Analyze", type="primary", disabled=not post.strip()):
        names = [model_name] + ([m for m in models if m != model_name][:1] if compare else [])
        cols = st.columns(len(names))
        for name, col in zip(names, cols):
            load_model(name)                      # load first so timing = inference only
            t0 = time.perf_counter()
            p = predict(name, [post])[0]
            result_card(name, p, (time.perf_counter() - t0) * 1000, col)


with tab_perf:
    if not metrics:
        st.info("`models/metrics.json` not found — it is created by the Colab notebook (section 8).")
    else:
        rows = {label_name(k): {"Accuracy": v["accuracy"], "Precision (macro)": v["precision_macro"],
                                "Recall (macro)": v["recall_macro"], "F1 (macro)": v["f1_macro"],
                                "Recall (hate)": v["recall_hate"], "Train time (min)": v.get("train_minutes")}
                for k, v in metrics["models"].items()}
        st.subheader("Test-set results")
        st.dataframe(pd.DataFrame(rows).T.style.format("{:.4f}", subset=["Accuracy", "Precision (macro)",
                     "Recall (macro)", "F1 (macro)", "Recall (hate)"]).highlight_max(axis=0, color="#035214"),
                     width="stretch")
        st.caption(f"Best model by macro-F1: **{label_name(metrics['best_model'])}** · "
                   f"settings: {metrics['config']} · split sizes: {metrics['sizes']}")
        img = MODELS_DIR / "comparison.png"
        if img.exists():
            st.image(str(img), width="stretch")
        st.markdown("""
- **Precision** – of posts flagged as hate, how many really are (low → innocent posts get flagged).
- **Recall** – of real hate posts, how many were caught (low → hate slips through).
- **Macro-F1** – balances both across the two classes; the main comparison metric.
""")

with tab_about:
    st.markdown("""
**Dataset:** 2016–2022 Hate Speech in Filipino (`mapsoriano/2016_2022_hate_speech_filipino`, CC-BY-4.0) —
27,383 election-related tweets, ~50/50 hate vs non-hate, usernames masked as `[USERNAME]`.

**Models:** `jcblaise/roberta-tagalog-base` (pretrained on Filipino text) and
`bert-base-multilingual-cased` (≈100 languages), fine-tuned with identical settings
(3 epochs, lr 2e-5, batch 8, fp16, max 128 tokens; best epoch chosen by validation macro-F1).

**Preprocessing:** case is **kept** (both tokenizers are cased — ALL-CAPS shouting and proper nouns carry meaning);
`[USERNAME]` / @mentions → `@user` so the placeholder doesn't break into sub-word pieces; URLs removed;
hashtag words kept; stretched letters shortened
(*grabeeee → grabee*); stopwords and word order kept. Each model folder stores the exact settings it was
trained with (`preprocess_config.json`), so the app always cleans text the same way as training.

**Limitations:** trained on political election tweets, so it mainly learns *political* hate speech and may
miss other topics, newer slang, or sarcasm. Predictions are meant to **flag posts for human review**, not
to make final moderation decisions.

*Nathaniel L. Arbasto · MSCS-2 · Intelligent Systems 2 Final Mini-project*
""")
