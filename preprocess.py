"""Shared text cleaning for the Taglish Hate Speech Detector.

The SAME code is pasted into Colab (cell 4), and each trained model folder stores the
settings it was trained with (preprocess_config.json), so the app cleans text exactly
like the training data for that model.
"""
import html
import re

# Settings used if a model folder has no preprocess_config.json
DEFAULT_CONFIG = {"lowercase": False, "username_mode": "replace"}

USER_TOKEN = "@user"          # standard placeholder (same convention as TweetEval / BERTweet)
_SENTINEL = ""          # private-use char: keeps the placeholder safe from other rules

_URL = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_USERNAME = re.compile(r"\[\s*username\s*\]", re.IGNORECASE)
_MENTION = re.compile(r"(?<![\w@])@\w+")
_HASHTAG = re.compile(r"#(\w+)")
_ELONGATED = re.compile(r"(\w)\1{2,}")           # "grabeeee" -> "grabee"
_SPACES = re.compile(r"\s+")


def clean_text(text, lowercase=False, username_mode="replace") -> str:
    """Clean one post.
    lowercase      – keep False for cased tokenizers (mBERT-cased, RoBERTa BPE): casing carries meaning
    username_mode  – 'replace' -> '@user' (clean 2-piece token) | 'strip' -> removed entirely
    Stopwords and word order are kept on purpose (transformers need the full context)."""
    if text is None:
        return ""
    text = html.unescape(str(text))
    text = _URL.sub(" ", text)
    text = _USERNAME.sub(f" {_SENTINEL} ", text)   # [USERNAME] would otherwise split into [, USER, NAME, ]
    text = _MENTION.sub(f" {_SENTINEL} ", text)
    text = _HASHTAG.sub(r"\1", text)               # "#Halalan2022" -> "Halalan2022"
    text = _ELONGATED.sub(r"\1\1", text)
    if lowercase:
        text = text.lower()
    text = _SPACES.sub(" ", text).strip()
    # collapse repeated placeholders ("@user @user @user" -> "@user")
    text = re.sub(f"{_SENTINEL}( {_SENTINEL})+", _SENTINEL, text)
    text = text.replace(_SENTINEL, USER_TOKEN if username_mode == "replace" else "")
    return _SPACES.sub(" ", text).strip()


def clean_with_config(text, cfg) -> str:
    cfg = {**DEFAULT_CONFIG, **(cfg or {})}
    return clean_text(text, cfg["lowercase"], cfg["username_mode"])
