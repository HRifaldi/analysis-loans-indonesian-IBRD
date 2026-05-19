from typing import Dict

import numpy as np
import pandas as pd


LOAN_TYPE_EXPLANATIONS: Dict[str, Dict[str, str]] = {
    "NPL": {
        "official": "Non-Pool Loan",
        "plain": "Model pinjaman lama yang tidak memakai mekanisme currency pool. Ini biasanya muncul pada proyek-proyek historis yang lebih tua di portofolio.",
    },
    "CPL": {
        "official": "Currency Pool Loan",
        "plain": "Pinjaman dengan biaya dan kewajiban yang terkait ke kumpulan mata uang, bukan satu mata uang tunggal. Untuk pembaca awam, ini berarti struktur pembiayaannya lebih dipengaruhi komposisi currency pool.",
    },
    "SCPD": {
        "official": "Single Currency Pool Loan - US",
        "plain": "Varian currency pool yang berfokus pada satu mata uang. Di dataset ini, labelnya terkait varian dolar AS. Secara sederhana, ini lebih terarah ke satu basis mata uang dibanding CPL umum.",
    },
    "SCL": {
        "official": "Single Currency Loan",
        "plain": "Pinjaman dalam satu mata uang tertentu, bukan dalam kumpulan mata uang. Ini biasanya lebih mudah dijelaskan ke pengguna non-teknis karena eksposur utamanya tidak bercampur banyak mata uang.",
    },
    "FSL": {
        "official": "Fixed Spread Loan",
        "plain": "Pinjaman dengan spread yang tetap di atas suku bunga acuan. Dalam bahasa sederhana, komponen spread-nya tidak berubah-ubah selama masa pinjaman, sehingga struktur biayanya lebih mudah dipantau dibanding spread yang bergerak.",
    },
}


def format_usd(value: float) -> str:
    return f"USD {value:,.0f}"


def format_usd_compact(value: float) -> str:
    if pd.isna(value):
        return "USD 0"

    abs_value = abs(float(value))
    if abs_value >= 1_000_000_000:
        return f"USD {value / 1_000_000_000:.2f}B"
    if abs_value >= 1_000_000:
        return f"USD {value / 1_000_000:.2f}M"
    if abs_value >= 1_000:
        return f"USD {value / 1_000:.2f}K"
    return f"USD {value:,.0f}"


def safe_ratio(numerator: float, denominator: float) -> float:
    if pd.isna(numerator) or pd.isna(denominator) or denominator == 0:
        return 0.0
    return float(numerator / denominator)


def infer_sector(project_name: str) -> str:
    if not isinstance(project_name, str):
        return "Other / Mixed"

    name = project_name.upper()

    if any(keyword in name for keyword in ["RAIL", "HIGHWAY", "ROAD", "TRANSPORT", "PORT", "MAR.", "AIRPORT", "TOLL"]):
        return "Transport"
    if any(keyword in name for keyword in ["WATER", "IRRIG", "SANIT", "FLOOD", "DRAIN"]):
        return "Water & Irrigation"
    if any(keyword in name for keyword in ["POWER", "ELECT", "ENER", "GEOTHERM", "GRID", "LISTR"]):
        return "Energy"
    if any(keyword in name for keyword in ["HEALTH", "COVID", "HOSP", "JKN", "NUTRITION"]):
        return "Health"
    if any(keyword in name for keyword in ["EDUC", "UNIV", "SCHOOL", "SKILL"]):
        return "Education"
    if any(keyword in name for keyword in ["AG", "AGRI", "FERTILIZER", "ESTATE", "RURAL", "VILLAGE"]):
        return "Agriculture & Rural"
    if any(keyword in name for keyword in ["URBAN", "HOUS", "CITY", "METRO", "SLUM", "UPLAND"]):
        return "Urban Development"
    if any(keyword in name for keyword in ["FISCAL", "FINANC", "DPL", "DPF", "POLICY", "TRADE", "INVEST", "HUMAN CAPITAL"]):
        return "Finance & Governance"
    if any(keyword in name for keyword in ["SOCIAL", "SERVICE", "COMMUNITY", "PUBLIC", "DEVT"]):
        return "Public Services"
    return "Other / Mixed"


def enrich_portfolio_frame(df: pd.DataFrame) -> pd.DataFrame:
    enriched = df.copy()
    enriched["efficiency_clean"] = enriched["efficiency"].replace([np.inf, -np.inf], np.nan)
    enriched["sector_inferred"] = enriched["project_name"].apply(infer_sector)
    enriched["cancellation_ratio"] = np.where(
        enriched["original_principal_amount_us"] > 0,
        enriched["cancelled_amount_us"] / enriched["original_principal_amount_us"],
        np.nan,
    )
    enriched["undisbursed_ratio"] = np.where(
        enriched["original_principal_amount_us"] > 0,
        enriched["undisbursed_amount"] / enriched["original_principal_amount_us"],
        np.nan,
    )
    return enriched


def build_loan_type_profile(df: pd.DataFrame) -> pd.DataFrame:
    profile = (
        df.groupby("loan_type", as_index=False)
        .agg(
            total_projects=("loan_number", "count"),
            avg_efficiency=("efficiency_clean", "mean"),
            avg_risk_score=("risk_score", "mean"),
            avg_cancellation_ratio=("cancellation_ratio", "mean"),
        )
        .sort_values("loan_type")
    )
    profile["official_name"] = profile["loan_type"].map(
        lambda x: LOAN_TYPE_EXPLANATIONS.get(x, {}).get("official", "Unknown")
    )
    profile["plain_explanation"] = profile["loan_type"].map(
        lambda x: LOAN_TYPE_EXPLANATIONS.get(x, {}).get("plain", "No description available.")
    )
    return profile
