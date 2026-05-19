from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


LOW_EFFICIENCY_FEATURES = [
    "original_principal_amount_us",
    "cancelled_amount_us",
    "interest_rate",
    "undisbursed_amount",
    "loans_held",
    "borrowers_obligation",
    "exchange_adjustment",
    "repaid_3rd_party",
    "sold_3rd_party",
    "board_approval_year",
    "first_repayment_year",
    "cancellation_ratio",
    "undisbursed_ratio",
    "loan_type",
    "loan_status",
    "borrower",
    "guarantor",
]

EFFICIENCY_REGRESSION_FEATURES = LOW_EFFICIENCY_FEATURES.copy()
HIGH_RISK_FEATURES = LOW_EFFICIENCY_FEATURES.copy()

CATEGORICAL_FEATURES = ["loan_type", "loan_status", "borrower", "guarantor"]


def prepare_modeling_frame(df: pd.DataFrame) -> pd.DataFrame:
    model_df = df.copy()

    date_cols = ["board_approval_date", "first_repayment_date"]
    for col in date_cols:
        model_df[col] = pd.to_datetime(model_df[col], errors="coerce")

    model_df["board_approval_year"] = model_df["board_approval_date"].dt.year
    model_df["first_repayment_year"] = model_df["first_repayment_date"].dt.year

    model_df["cancellation_ratio"] = np.where(
        model_df["original_principal_amount_us"] > 0,
        model_df["cancelled_amount_us"] / model_df["original_principal_amount_us"],
        np.nan,
    )
    model_df["undisbursed_ratio"] = np.where(
        model_df["original_principal_amount_us"] > 0,
        model_df["undisbursed_amount"] / model_df["original_principal_amount_us"],
        np.nan,
    )
    model_df["low_efficiency"] = model_df["efficiency"] < 0.8
    return model_df


def build_preprocessor(feature_cols: Iterable[str]) -> ColumnTransformer:
    feature_cols = list(feature_cols)
    categorical = [col for col in CATEGORICAL_FEATURES if col in feature_cols]
    numeric = [col for col in feature_cols if col not in categorical]

    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(handle_unknown="ignore"),
                        ),
                    ]
                ),
                categorical,
            ),
        ]
    )


def run_classification_benchmark(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: Iterable[str],
    models: Optional[Dict[str, object]] = None,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Pipeline], Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]]:
    model_df = df[df[target_col].notna()].copy()
    model_df = model_df.replace([np.inf, -np.inf], np.nan)

    X = model_df[list(feature_cols)]
    y = model_df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=random_state,
        stratify=y,
    )

    if models is None:
        models = {
            "Logistic Regression": LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=random_state,
            ),
            "Random Forest Classifier": RandomForestClassifier(
                n_estimators=300,
                random_state=random_state,
                class_weight="balanced",
            ),
        }

    preprocessor = build_preprocessor(feature_cols)
    fitted_models = {}
    rows = []

    for name, model in models.items():
        pipeline = Pipeline(
            steps=[("preprocessor", preprocessor), ("model", model)]
        )
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        fitted_models[name] = pipeline
        rows.append(
            {
                "model": name,
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "precision": float(precision_score(y_test, y_pred, zero_division=0)),
                "recall": float(recall_score(y_test, y_pred, zero_division=0)),
                "f1": float(f1_score(y_test, y_pred, zero_division=0)),
                "roc_auc": float(roc_auc_score(y_test, y_proba)),
            }
        )

    results = pd.DataFrame(rows).sort_values(
        ["f1", "roc_auc"], ascending=False
    )
    return results, fitted_models, (X_train, X_test, y_train, y_test)


def run_regression_benchmark(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: Iterable[str],
    models: Optional[Dict[str, object]] = None,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Pipeline], Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]]:
    model_df = df[df[target_col].notna()].copy()
    model_df = model_df.replace([np.inf, -np.inf], np.nan)

    X = model_df[list(feature_cols)]
    y = model_df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=random_state,
    )

    if models is None:
        models = {
            "Linear Regression": LinearRegression(),
            "Ridge Regression": Ridge(alpha=1.0),
            "Random Forest Regressor": RandomForestRegressor(
                n_estimators=300,
                random_state=random_state,
            ),
        }

    preprocessor = build_preprocessor(feature_cols)
    fitted_models = {}
    rows = []

    for name, model in models.items():
        pipeline = Pipeline(
            steps=[("preprocessor", preprocessor), ("model", model)]
        )
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        rmse = mean_squared_error(y_test, y_pred) ** 0.5

        fitted_models[name] = pipeline
        rows.append(
            {
                "model": name,
                "mae": float(mean_absolute_error(y_test, y_pred)),
                "rmse": float(rmse),
                "r2": float(r2_score(y_test, y_pred)),
            }
        )

    results = pd.DataFrame(rows).sort_values(["r2", "rmse"], ascending=[False, True])
    return results, fitted_models, (X_train, X_test, y_train, y_test)


def extract_feature_importance(
    fitted_pipeline: Pipeline,
    top_n: int = 10,
) -> pd.DataFrame:
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    model = fitted_pipeline.named_steps["model"]
    feature_names = preprocessor.get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        importance = model.feature_importances_
    elif hasattr(model, "coef_"):
        importance = np.abs(model.coef_).ravel()
    else:
        raise ValueError("Model does not expose feature importance or coefficients.")

    return (
        pd.DataFrame({"feature": feature_names, "importance": importance})
        .sort_values("importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
