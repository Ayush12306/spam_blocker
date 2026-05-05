from __future__ import annotations

import json
from pathlib import Path

from flask import Flask, jsonify, request
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.inference import load_artifacts, predict_message
from src.preprocessing import get_stop_words

MAX_TEXT_LENGTH = 10000
MODEL_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "best_model.joblib"
VECTORIZER_PATH = Path(__file__).resolve().parents[1] / "artifacts" / "tfidf.joblib"

app = Flask(__name__)

_MODEL = None
_VECTORIZER = None
_STOP_WORDS = None


def _load_runtime_bundle():
    global _MODEL, _VECTORIZER, _STOP_WORDS
    if _MODEL is None or _VECTORIZER is None or _STOP_WORDS is None:
        if not MODEL_PATH.exists() or not VECTORIZER_PATH.exists():
            raise FileNotFoundError("Model artifacts are missing from artifacts/ directory.")
        _MODEL, _VECTORIZER = load_artifacts(str(MODEL_PATH), str(VECTORIZER_PATH))
        try:
            _STOP_WORDS = get_stop_words()
        except LookupError:
            _STOP_WORDS = set(ENGLISH_STOP_WORDS)
    return _MODEL, _VECTORIZER, _STOP_WORDS


def _bad_request(message: str):
    return jsonify({"error": "bad_request", "message": message}), 400


@app.route("/api/predict", methods=["POST"])
def predict():
    if not request.is_json:
        return _bad_request("Content-Type must be application/json.")

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return _bad_request("Invalid JSON body.")

    text = payload.get("text")
    if not isinstance(text, str):
        return _bad_request("Field 'text' is required and must be a string.")

    if not text.strip():
        return _bad_request("Field 'text' cannot be empty.")

    if len(text) > MAX_TEXT_LENGTH:
        return _bad_request(f"Field 'text' exceeds max length ({MAX_TEXT_LENGTH}).")

    try:
        model, vectorizer, stop_words = _load_runtime_bundle()
        result = predict_message(text, model, vectorizer, stop_words)
        return jsonify(result), 200
    except FileNotFoundError as exc:
        return jsonify({"error": "server_error", "message": str(exc)}), 500
    except Exception:
        return jsonify({"error": "server_error", "message": "Prediction failed unexpectedly."}), 500


@app.route("/api/predict", methods=["GET", "PUT", "PATCH", "DELETE"])
def predict_method_not_allowed():
    return jsonify({"error": "method_not_allowed", "message": "Use POST /api/predict."}), 405

