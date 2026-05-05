from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC


@dataclass
class TrainingArtifacts:
    vectorizer: TfidfVectorizer
    best_model_name: str
    best_model: object
    model_results: pd.DataFrame
    models: dict
    X_test_tfidf: object
    y_test: np.ndarray


def split_data(cleaned_text: pd.Series, labels: pd.Series):
    return train_test_split(
        cleaned_text,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )


def _model_score(model, X_test_tfidf, y_test):
    y_pred = model.predict(X_test_tfidf)
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test_tfidf)[:, 1]
    else:
        y_score = model.decision_function(X_test_tfidf)
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_score),
    }


def train_and_select_model(X_train, y_train, X_test, y_test) -> TrainingArtifacts:
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)

    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Linear SVM": SVC(kernel="linear", probability=True, random_state=42),
    }

    rows = []
    for name, model in models.items():
        model.fit(X_train_tfidf, y_train)
        score = _model_score(model, X_test_tfidf, y_test)
        rows.append({"model": name, **score})

    results = pd.DataFrame(rows).sort_values(
        by=["roc_auc", "f1", "accuracy", "model"],
        ascending=[False, False, False, True],
    )
    best_model_name = results.iloc[0]["model"]
    best_model = models[best_model_name]

    return TrainingArtifacts(
        vectorizer=vectorizer,
        best_model_name=best_model_name,
        best_model=best_model,
        model_results=results.reset_index(drop=True),
        models=models,
        X_test_tfidf=X_test_tfidf,
        y_test=np.asarray(y_test),
    )

