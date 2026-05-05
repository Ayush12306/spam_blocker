from __future__ import annotations

import json
from pathlib import Path

import nltk

from src.data_loading import load_sms_dataset, validate_sms_dataset
from src.evaluation import (
    build_classification_report,
    save_confusion_matrix_plot,
    save_label_distribution_plot,
    save_length_distribution_plot,
)
from src.inference import predict_message, save_artifacts
from src.preprocessing import add_preprocessed_columns, get_stop_words
from src.training import split_data, train_and_select_model


def main() -> None:
    nltk.download("stopwords", quiet=True)
    df = load_sms_dataset()
    report = validate_sms_dataset(df)

    stop_words = get_stop_words()
    df = add_preprocessed_columns(df, stop_words)

    save_label_distribution_plot(df, Path("images/spam_vs_ham.png"))
    save_length_distribution_plot(df, Path("images/length_distribution.png"))

    X_train, X_test, y_train, y_test = split_data(df["cleaned"], df["label_num"])
    artifacts = train_and_select_model(X_train, y_train, X_test, y_test)

    vectorizer = artifacts.vectorizer
    best_model = artifacts.best_model
    y_pred = best_model.predict(artifacts.X_test_tfidf)
    report_text = build_classification_report(artifacts.y_test, y_pred)
    save_confusion_matrix_plot(artifacts.y_test, y_pred, Path("images/confusion_matrix.png"))

    metrics_payload = {
        "data_validation": {
            "row_count": report.row_count,
            "column_count": report.column_count,
            "labels": sorted(report.labels),
            "null_counts": report.null_counts,
        },
        "best_model": artifacts.best_model_name,
        "model_results": artifacts.model_results.to_dict(orient="records"),
        "classification_report": report_text,
    }
    metrics_json = json.dumps(metrics_payload, indent=2)
    save_artifacts(
        best_model=best_model,
        vectorizer=vectorizer,
        path_config={
            "model_path": "artifacts/best_model.joblib",
            "vectorizer_path": "artifacts/tfidf.joblib",
            "metrics_path": "artifacts/metrics_summary.json",
            "label_map_path": "artifacts/label_map.json",
            "metrics_json": metrics_json,
        },
    )

    sample_messages = [
        "Congratulations! You've won a free iPhone. Click now to claim.",
        "URGENT! Your account has been compromised. Verify details now.",
        "Hey, are we still meeting at 5 today?",
        "Can you send me the notes from class?",
        "Limited-time offer only for selected users. Reply YES.",
        "Your OTP is 390221. Do not share it with anyone.",
    ]
    predictions = [predict_message(m, best_model, vectorizer, stop_words) for m in sample_messages]
    Path("artifacts/sample_predictions.json").write_text(
        json.dumps(predictions, indent=2),
        encoding="utf-8",
    )

    print("Best model:", artifacts.best_model_name)
    print(artifacts.model_results.to_string(index=False))
    print(report_text)


if __name__ == "__main__":
    main()

