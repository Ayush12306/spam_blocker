from __future__ import annotations

from pathlib import Path

import nltk
import streamlit as st

from src.inference import load_artifacts, predict_message
from src.preprocessing import get_stop_words

MODEL_PATH = Path("artifacts/best_model.joblib")
VECTORIZER_PATH = Path("artifacts/tfidf.joblib")


@st.cache_resource
def get_model_bundle():
    nltk.download("stopwords", quiet=True)
    model, vectorizer = load_artifacts(str(MODEL_PATH), str(VECTORIZER_PATH))
    stop_words = get_stop_words()
    return model, vectorizer, stop_words


def main() -> None:
    st.set_page_config(page_title="Spam Classifier", page_icon="📩", layout="centered")
    st.title("Spam Classifier")
    st.caption("Classify SMS or email text as spam or ham.")

    if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
        st.error(
            "Model artifacts are missing. Run `python run_pipeline.py` first to generate files in `artifacts/`."
        )
        st.stop()

    model, vectorizer, stop_words = get_model_bundle()

    user_text = st.text_area(
        "Enter message content",
        height=180,
        placeholder="Paste SMS or email text here...",
    )

    classify_col, clear_col = st.columns([1, 1])
    classify_clicked = classify_col.button("Classify", type="primary", use_container_width=True)
    clear_clicked = clear_col.button("Clear", use_container_width=True)

    if clear_clicked:
        st.rerun()

    if classify_clicked:
        if not user_text.strip():
            st.warning("Please enter a message before classifying.")
            st.stop()

        result = predict_message(user_text, model, vectorizer, stop_words)
        label = result["label"]
        confidence = result["confidence"]
        spam_probability = result["spam_probability"]

        if label == "spam":
            st.error(f"Prediction: SPAM ({confidence:.2f}% confidence)")
        else:
            st.success(f"Prediction: HAM ({confidence:.2f}% confidence)")

        st.metric(label="Spam Probability", value=f"{spam_probability:.2f}%")
        st.caption("Preprocessed text used by model:")
        st.code(result["cleaned_text"] or "[empty after cleaning]")


if __name__ == "__main__":
    main()

