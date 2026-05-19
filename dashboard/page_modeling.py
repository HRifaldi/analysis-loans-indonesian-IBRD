from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis_utils import load_loan_data
from src.dashboard_utils import enrich_portfolio_frame
from src.modeling_utils import (
    EFFICIENCY_REGRESSION_FEATURES,
    HIGH_RISK_FEATURES,
    LOW_EFFICIENCY_FEATURES,
    extract_feature_importance,
    prepare_modeling_frame,
    run_classification_benchmark,
    run_regression_benchmark,
)


@st.cache_data
def load_modeling_bundle(data_path: Path):
    df = load_loan_data(data_path)
    enriched = enrich_portfolio_frame(df)
    model_df = prepare_modeling_frame(enriched)
    return df, model_df


def build_classification_examples(base_df, fitted_model, split_bundle, target_col, score_col, top_n=8):
    _, x_test, y_train, y_test = split_bundle
    examples = base_df.loc[x_test.index, [
        "project_name",
        "loan_type",
        "loan_status",
        "efficiency",
        "risk_score",
        "due_to_ibrd_us",
        "repaid_to_ibrd_us",
    ]].copy()
    examples["actual_label"] = y_test.astype(int)
    examples["predicted_label"] = fitted_model.predict(x_test).astype(int)
    examples[score_col] = fitted_model.predict_proba(x_test)[:, 1]

    prioritized = examples.sort_values(score_col, ascending=False).head(top_n).copy()
    return prioritized


def build_regression_examples(base_df, fitted_model, split_bundle, top_n=8):
    _, x_test, y_train, y_test = split_bundle
    predictions = fitted_model.predict(x_test)
    examples = base_df.loc[x_test.index, [
        "project_name",
        "loan_type",
        "loan_status",
    ]].copy()
    examples["actual_efficiency"] = y_test
    examples["predicted_efficiency"] = predictions
    examples["absolute_error"] = (examples["actual_efficiency"] - examples["predicted_efficiency"]).abs()

    prioritized = examples.sort_values("predicted_efficiency").head(top_n).copy()
    return prioritized


def clean_feature_labels(feature_importance: pd.DataFrame) -> pd.DataFrame:
    cleaned = feature_importance.copy()
    cleaned["feature"] = (
        cleaned["feature"]
        .str.replace("num__", "", regex=False)
        .str.replace("cat__", "", regex=False)
        .str.replace("_", " ", regex=False)
        .str.title()
    )
    return cleaned


@st.cache_data
def run_all_models(model_df):
    low_eff_results, low_eff_models, low_eff_split = run_classification_benchmark(
        model_df,
        target_col="low_efficiency",
        feature_cols=LOW_EFFICIENCY_FEATURES,
    )
    reg_results, reg_models, reg_split = run_regression_benchmark(
        model_df,
        target_col="efficiency",
        feature_cols=EFFICIENCY_REGRESSION_FEATURES,
    )
    high_risk_df = model_df[model_df["risk_score"].notna()].copy()
    high_risk_results, high_risk_models, high_risk_split = run_classification_benchmark(
        high_risk_df,
        target_col="high_risk",
        feature_cols=HIGH_RISK_FEATURES,
    )

    low_eff_best = low_eff_results.iloc[0]["model"]
    reg_best = reg_results.iloc[0]["model"]
    high_risk_best = high_risk_results.iloc[0]["model"]

    return {
        "low_eff_results": low_eff_results,
        "reg_results": reg_results,
        "high_risk_results": high_risk_results,
        "low_eff_importance": clean_feature_labels(
            extract_feature_importance(low_eff_models[low_eff_best], top_n=10)
        ),
        "reg_importance": clean_feature_labels(
            extract_feature_importance(reg_models[reg_best], top_n=10)
        ),
        "high_risk_importance": clean_feature_labels(
            extract_feature_importance(high_risk_models[high_risk_best], top_n=10)
        ),
        "low_eff_examples": build_classification_examples(
            model_df,
            low_eff_models[low_eff_best],
            low_eff_split,
            target_col="low_efficiency",
            score_col="low_efficiency_probability",
        ),
        "reg_examples": build_regression_examples(
            model_df,
            reg_models[reg_best],
            reg_split,
        ),
        "high_risk_examples": build_classification_examples(
            high_risk_df,
            high_risk_models[high_risk_best],
            high_risk_split,
            target_col="high_risk",
            score_col="high_risk_probability",
        ),
    }


def render():
    data_path = ROOT / "data" / "list_of_ibrd_loans_indonesia.csv"
    _, model_df = load_modeling_bundle(data_path)
    model_results = run_all_models(model_df)

    st.title("Modeling")
    st.caption("Halaman ini khusus untuk benchmark machine learning dan penjelasan hasil model.")

    st.info(
        "Model di sini sebaiknya dibaca sebagai alat bantu monitoring dan prioritisasi portofolio. "
        "Mereka sangat berguna untuk menunjukkan pola, tetapi bukan pengganti keputusan kebijakan."
    )

    overview1, overview2, overview3 = st.columns(3)
    overview1.metric(
        "Best Low Efficiency Model",
        model_results["low_eff_results"].iloc[0]["model"],
        f"F1: {model_results['low_eff_results'].iloc[0]['f1']:.4f}",
    )
    overview2.metric(
        "Best Efficiency Regression",
        model_results["reg_results"].iloc[0]["model"],
        f"R2: {model_results['reg_results'].iloc[0]['r2']:.4f}",
    )
    overview3.metric(
        "Best High Risk Model",
        model_results["high_risk_results"].iloc[0]["model"],
        f"F1: {model_results['high_risk_results'].iloc[0]['f1']:.4f}",
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "Low Efficiency Classification",
            "Efficiency Regression",
            "High Risk Classification",
        ]
    )

    with tab1:
        st.markdown(
            """
Model ini menjawab pertanyaan: **apakah proyek cenderung masuk kelompok efisiensi rendah atau tidak?**

Untuk pembaca non-teknis, kegunaannya sederhana: model ini membantu membuat *watchlist* proyek yang kemungkinan belum menyerap dana secara optimal.
"""
        )
        st.dataframe(
            model_results["low_eff_results"].style.format(
                {
                    "accuracy": "{:.4f}",
                    "precision": "{:.4f}",
                    "recall": "{:.4f}",
                    "f1": "{:.4f}",
                    "roc_auc": "{:.4f}",
                }
            ),
            use_container_width=True,
        )
        st.markdown(
            """
**Contoh hasil model:** tabel di bawah menunjukkan contoh proyek yang oleh model paling kuat dianggap berisiko `low efficiency`.

Cara membacanya:
- `actual_label = 1` berarti di data asli proyek memang masuk kategori efisiensi rendah
- `predicted_label = 1` berarti model juga menandainya sebagai watchlist
- `low_efficiency_probability` makin mendekati 1 berarti keyakinan model makin tinggi
"""
        )
        st.dataframe(
            model_results["low_eff_examples"].style.format(
                {
                    "efficiency": "{:.2f}",
                    "risk_score": "{:.2f}",
                    "low_efficiency_probability": "{:.2f}",
                }
            ),
            use_container_width=True,
        )
        st.caption("Driver di bawah menunjukkan faktor yang paling sering membantu model membedakan proyek efisiensi rendah vs tidak.")
        st.bar_chart(model_results["low_eff_importance"].set_index("feature")["importance"])
        st.dataframe(model_results["low_eff_importance"], use_container_width=True)

    with tab2:
        st.markdown(
            """
Model ini mencoba **memperkirakan nilai efisiensi proyek secara langsung**.

Untuk pembaca non-teknis, ini berguna saat kita tidak hanya ingin label `baik/buruk`, tetapi juga ingin estimasi seberapa baik dana pinjaman kemungkinan dipakai.
"""
        )
        st.dataframe(
            model_results["reg_results"].style.format(
                {"mae": "{:.4f}", "rmse": "{:.4f}", "r2": "{:.4f}"}
            ),
            use_container_width=True,
        )
        st.markdown(
            """
**Contoh hasil model:** tabel di bawah memperlihatkan beberapa proyek dengan `predicted_efficiency` terendah menurut model.

Cara membacanya:
- `actual_efficiency` adalah nilai efisiensi asli dari data
- `predicted_efficiency` adalah perkiraan model
- `absolute_error` menunjukkan seberapa jauh prediksi model dari nilai aslinya
"""
        )
        st.dataframe(
            model_results["reg_examples"].style.format(
                {
                    "actual_efficiency": "{:.2f}",
                    "predicted_efficiency": "{:.2f}",
                    "absolute_error": "{:.2f}",
                }
            ),
            use_container_width=True,
        )
        st.caption("Driver di bawah menunjukkan faktor yang paling berpengaruh terhadap perkiraan nilai efisiensi proyek.")
        st.bar_chart(model_results["reg_importance"].set_index("feature")["importance"])
        st.dataframe(model_results["reg_importance"], use_container_width=True)

    with tab3:
        st.markdown(
            """
Model ini menjawab pertanyaan: **apakah sebuah pinjaman cenderung masuk kategori risiko utang tinggi atau tidak?**

Untuk pembaca non-teknis, ini membantu memilih proyek mana yang layak diprioritaskan dalam pengawasan outstanding debt.
"""
        )
        st.dataframe(
            model_results["high_risk_results"].style.format(
                {
                    "accuracy": "{:.4f}",
                    "precision": "{:.4f}",
                    "recall": "{:.4f}",
                    "f1": "{:.4f}",
                    "roc_auc": "{:.4f}",
                }
            ),
            use_container_width=True,
        )
        st.markdown(
            """
**Contoh hasil model:** tabel di bawah menunjukkan contoh proyek yang paling kuat dianggap `high risk` oleh model.

Cara membacanya:
- `actual_label = 1` berarti di data asli proyek memang high risk
- `predicted_label = 1` berarti model juga memberi sinyal high risk
- `high_risk_probability` makin tinggi berarti model makin yakin outstanding burden proyek itu perlu perhatian
"""
        )
        st.dataframe(
            model_results["high_risk_examples"].style.format(
                {
                    "efficiency": "{:.2f}",
                    "risk_score": "{:.2f}",
                    "due_to_ibrd_us": "{:,.0f}",
                    "repaid_to_ibrd_us": "{:,.0f}",
                    "high_risk_probability": "{:.2f}",
                }
            ),
            use_container_width=True,
        )
        st.caption("Driver di bawah menunjukkan faktor yang paling membantu model mengidentifikasi proyek dengan risiko utang lebih tinggi.")
        st.bar_chart(model_results["high_risk_importance"].set_index("feature")["importance"])
        st.dataframe(model_results["high_risk_importance"], use_container_width=True)
