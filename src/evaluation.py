from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix


def save_label_distribution_plot(df, output_path: Path) -> None:
    sns.set_style("whitegrid")
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="label", order=["ham", "spam"], palette=["#4c72b0", "#dd8452"])
    plt.title("Spam vs Ham Message Count")
    plt.xlabel("Label")
    plt.ylabel("Count")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_length_distribution_plot(df, output_path: Path) -> None:
    sns.set_style("whitegrid")
    plt.figure(figsize=(8, 5))
    for label, color in [("ham", "#4c72b0"), ("spam", "#dd8452")]:
        subset = df.loc[df["label"] == label, "length"]
        sns.histplot(subset, kde=True, bins=50, stat="density", label=label, color=color, alpha=0.4)
    plt.title("Message Length Distribution")
    plt.xlabel("Message Length")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_confusion_matrix_plot(y_true, y_pred, output_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["ham", "spam"], yticklabels=["ham", "spam"])
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=150)
    plt.close()


def build_classification_report(y_true, y_pred) -> str:
    return classification_report(y_true, y_pred, target_names=["ham", "spam"])

