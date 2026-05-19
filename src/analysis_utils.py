from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd


RENAME_MAP = {
    "original_principal_amount": "original_principal_amount_us",
    "disbursed_amount": "disbursed_amount_us",
    "repaid_to_ibrd": "repaid_to_ibrd_us",
    "due_to_ibrd": "due_to_ibrd_us",
    "cancelled_amount": "cancelled_amount_us",
}

NUMERIC_COLS = [
    "original_principal_amount_us",
    "disbursed_amount_us",
    "repaid_to_ibrd_us",
    "due_to_ibrd_us",
    "cancelled_amount_us",
]


def load_loan_data(data_path: Union[str, Path]) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    df.columns = (
        df.columns.str.lower()
        .str.replace(r"[ /]", "_", regex=True)
        .str.replace(r"[^a-z0-9_]", "", regex=True)
        .str.replace(r"_+", "_", regex=True)
        .str.strip("_")
    )
    df = df.rename(columns=RENAME_MAP)

    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["efficiency"] = np.where(
        df["original_principal_amount_us"] > 0,
        df["disbursed_amount_us"] / df["original_principal_amount_us"],
        np.nan,
    )

    denominator = df["repaid_to_ibrd_us"] + df["due_to_ibrd_us"]
    df["risk_score"] = np.where(
        denominator > 0,
        df["due_to_ibrd_us"] / denominator,
        np.nan,
    )
    df["high_risk"] = df["risk_score"] > 0.5
    return df


def build_summary(df: pd.DataFrame) -> pd.Series:
    return df[
        [
            "original_principal_amount_us",
            "disbursed_amount_us",
            "repaid_to_ibrd_us",
            "due_to_ibrd_us",
            "cancelled_amount_us",
        ]
    ].sum()


def loan_type_efficiency(df: pd.DataFrame) -> pd.Series:
    clean_df = df.replace([np.inf, -np.inf], np.nan)
    return clean_df.groupby("loan_type")["efficiency"].mean().sort_values()


def top_risk_projects(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    return df.sort_values("risk_score", ascending=False)[
        ["project_name", "loan_type", "risk_score"]
    ].head(n)
