from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

DATA_URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
EXPECTED_COLUMNS = ["label", "message"]
VALID_LABELS = {"ham", "spam"}


@dataclass(frozen=True)
class DataValidationReport:
    row_count: int
    column_count: int
    null_counts: dict
    labels: set


def load_sms_dataset(url: str = DATA_URL) -> pd.DataFrame:
    df = pd.read_csv(url, sep="\t", header=None, names=EXPECTED_COLUMNS)
    validate_sms_dataset(df)
    return df


def validate_sms_dataset(df: pd.DataFrame) -> DataValidationReport:
    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(f"Expected columns {EXPECTED_COLUMNS}, got {list(df.columns)}")
    if df["message"].isnull().any():
        raise ValueError("Found null values in message column")
    if df["label"].isnull().any():
        raise ValueError("Found null values in label column")
    labels = set(df["label"].unique())
    if not labels.issubset(VALID_LABELS):
        raise ValueError(f"Invalid labels found: {labels - VALID_LABELS}")
    if len(df) < 5000:
        raise ValueError(f"Unexpectedly small dataset: {len(df)} rows")
    return DataValidationReport(
        row_count=len(df),
        column_count=df.shape[1],
        null_counts=df.isnull().sum().to_dict(),
        labels=labels,
    )

