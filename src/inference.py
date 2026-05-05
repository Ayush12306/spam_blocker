from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np

from src.preprocessing import clean_text


def save_artifacts(best_model, vectorizer, path_config: dict) -> None:
    model_path = Path(path_config["model_path"])
    vectorizer_path = Path(path_config["vectorizer_path"])
    metrics_path = Path(path_config["metrics_path"])
    label_map_path = Path(path_config["label_map_path"])

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, model_path)
    joblib.dump(vectorizer, vectorizer_path)
    metrics_path.write_text(path_config["metrics_json"], encoding="utf-8")
    label_map_path.write_text('{"ham": 0, "spam": 1}', encoding="utf-8")


def load_artifacts(model_path: str, vectorizer_path: str):
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer


def predict_message(text: str, model, vectorizer, stop_words: set[str]) -> dict:
    cleaned = clean_text(text, stop_words)
    features = vectorizer.transform([cleaned])
    pred_num = int(model.predict(features)[0])

    if hasattr(model, "predict_proba"):
        spam_confidence = float(model.predict_proba(features)[0][1])
    else:
        raw_score = float(model.decision_function(features)[0])
        spam_confidence = float(1 / (1 + np.exp(-raw_score)))

    label = "spam" if pred_num == 1 else "ham"
    confidence = spam_confidence if label == "spam" else 1 - spam_confidence
    return {
        "label": label,
        "confidence": round(confidence * 100, 2),
        "spam_probability": round(spam_confidence * 100, 2),
        "cleaned_text": cleaned,
    }

