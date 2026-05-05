from __future__ import annotations

import re
import string
from typing import TYPE_CHECKING
from typing import Iterable

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

LABEL_MAP = {"ham": 0, "spam": 1}

if TYPE_CHECKING:
    import pandas as pd


def get_stop_words(extra_stop_words: Iterable[str] | None = None) -> set[str]:
    try:
        from nltk.corpus import stopwords  # Imported lazily to keep inference runtime flexible.

        words = set(stopwords.words("english"))
    except Exception:
        words = set(ENGLISH_STOP_WORDS)
    if extra_stop_words:
        words.update(extra_stop_words)
    return words


def clean_text(text: str, stop_words: set[str]) -> str:
    lowered = text.lower()
    no_punct = lowered.translate(str.maketrans("", "", string.punctuation))
    no_digits = re.sub(r"\d+", "", no_punct)
    normalized = re.sub(r"\s+", " ", no_digits).strip()
    tokens = [token for token in normalized.split(" ") if token and token not in stop_words]
    return " ".join(tokens)


def add_preprocessed_columns(df: "pd.DataFrame", stop_words: set[str]) -> "pd.DataFrame":
    out = df.copy()
    out["length"] = out["message"].apply(len)
    out["cleaned"] = out["message"].apply(lambda txt: clean_text(txt, stop_words))
    out["label_num"] = out["label"].map(LABEL_MAP)
    if out["label_num"].isnull().any():
        raise ValueError("Found unmapped labels while encoding label_num")
    return out
