from pathlib import Path
import html
import sys
from textwrap import shorten

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis_utils import build_summary, load_loan_data
from src.dashboard_utils import (
    LOAN_TYPE_EXPLANATIONS,
    build_loan_type_profile,
    enrich_portfolio_frame,
    format_usd,
    format_usd_compact,
    safe_ratio,
)


SECTOR_EXPLANATIONS = {
    "Transport": "Proyek jalan, rel, pelabuhan, bandara, atau transportasi.",
    "Water & Irrigation": "Proyek air bersih, irigasi, sanitasi, banjir, atau drainase.",
    "Energy": "Proyek listrik, energi, geothermal, jaringan, atau pembangkit.",
    "Health": "Proyek kesehatan, rumah sakit, COVID, gizi, atau layanan medis.",
    "Education": "Proyek pendidikan, sekolah, universitas, atau pelatihan.",
    "Agriculture & Rural": "Proyek pertanian, desa, rural development, atau pangan.",
    "Urban Development": "Proyek kota, perumahan, kawasan urban, atau slum upgrading.",
    "Finance & Governance": "Proyek kebijakan fiskal, keuangan, investasi, tata kelola, atau reformasi.",
    "Public Services": "Proyek layanan publik, komunitas, atau pelayanan sosial.",
    "Other / Mixed": "Nama proyek terlalu umum atau mencampur beberapa tema, jadi tidak aman dimasukkan ke satu sektor spesifik.",
}

LOAN_TYPE_SIMPLE = {
    "CPL": "Pinjaman lama yang memakai kumpulan beberapa mata uang.",
    "FSL": "Pinjaman dengan spread tetap. Banyak pinjaman aktif ada di tipe ini.",
    "NPL": "Pinjaman lama non-pool. Biasanya muncul pada proyek historis.",
    "SCL": "Pinjaman dalam satu mata uang tertentu.",
    "SCPD": "Pinjaman single currency pool, di data ini terkait USD.",
}


@st.cache_data
def load_visual_data(data_path: Path):
    df = load_loan_data(data_path)
    enriched = enrich_portfolio_frame(df)
    summary = build_summary(df)
    loan_type_profile = build_loan_type_profile(enriched)
    return df, enriched, summary, loan_type_profile


def shorten_name(value: str, width: int = 42) -> str:
    return shorten(str(value), width=width, placeholder="...")


def make_clean_table(df: pd.DataFrame, money_cols=None, percent_cols=None) -> pd.DataFrame:
    table = df.copy()
    for col in money_cols or []:
        if col in table:
            table[col] = table[col].apply(format_usd_compact)
    for col in percent_cols or []:
        if col in table:
            table[col] = table[col].apply(lambda x: f"{x:.1%}" if pd.notna(x) else "-")
    return table


def add_status_badge(value: str, tone: str = "danger") -> str:
    return f"<span class='status-badge status-{tone}'>{html.escape(value)}</span>"


def display_table(df: pd.DataFrame):
    table = df.reset_index(drop=True).copy()
    table.insert(0, "No", range(1, len(table) + 1))
    st.markdown(
        f"<div class='simple-table-wrap'>{table.to_html(index=False, escape=False)}</div>",
        unsafe_allow_html=True,
    )


def compact_metric_usd(value: float) -> str:
    return format_usd_compact(value).replace("USD ", "$")


def format_chart_value(value: float, is_percent: bool) -> str:
    if is_percent:
        return f"{value:.1%}"
    return format_usd_compact(value)


def simple_horizontal_bar(data, x_col, y_col, title, xlabel, color="#2e7d73", is_percent=False):
    chart = data[[y_col, x_col]].copy()
    chart[x_col] = pd.to_numeric(chart[x_col], errors="coerce").fillna(0)
    chart = chart.sort_values(x_col, ascending=False)

    max_value = 1.0 if is_percent else float(chart[x_col].max())
    if max_value <= 0:
        max_value = 1.0

    rows = []
    for _, row in chart.iterrows():
        value = float(row[x_col])
        width = max(2, min(100, (value / max_value) * 100)) if value > 0 else 2
        rows.append(
            "<div class='bar-row'>"
            f"<div class='bar-label'>{html.escape(str(row[y_col]))}</div>"
            "<div class='bar-track'>"
            f"<div class='bar-fill' style='width:{width:.1f}%; background:{color};'></div>"
            f"<span class='bar-value'>{html.escape(format_chart_value(value, is_percent))}</span>"
            "</div>"
            "</div>"
        )

    st.markdown(
        "<div class='html-chart'>"
        f"<div class='chart-title'>{html.escape(title)}</div>"
        f"<div class='chart-subtitle'>{html.escape(xlabel)}</div>"
        f"{''.join(rows)}"
        "</div>",
        unsafe_allow_html=True,
    )


def render():
    st.markdown(
        """
<style>
.simple-table-wrap {
    overflow-x: auto;
    margin: 0.75rem 0 1.2rem;
}
.simple-table-wrap table {
    width: 100%;
    border-collapse: collapse;
    background: rgba(255, 252, 245, 0.92);
    border: 1px solid rgba(23, 75, 63, 0.16);
    border-radius: 14px;
    overflow: hidden;
    font-size: 0.92rem;
}
.simple-table-wrap th {
    background: #174b3f;
    color: #fff8ed;
    text-align: left;
    padding: 10px 12px;
    white-space: nowrap;
}
.simple-table-wrap td {
    color: #17211d;
    padding: 9px 12px;
    border-top: 1px solid rgba(23, 75, 63, 0.12);
    vertical-align: top;
}
.simple-table-wrap tr:nth-child(even) td {
    background: rgba(242, 223, 189, 0.25);
}
.status-badge {
    display: inline-block;
    border-radius: 999px;
    padding: 4px 10px;
    font-weight: 800;
    font-size: 0.78rem;
    white-space: nowrap;
}
.status-danger {
    background: #ffe2d8;
    color: #8e321f;
}
.html-chart {
    background: rgba(255, 252, 245, 0.92);
    border: 1px solid rgba(23, 75, 63, 0.14);
    border-radius: 18px;
    padding: 18px 18px 12px;
    margin: 0.8rem 0 1.2rem;
    box-shadow: 0 14px 34px rgba(30, 50, 42, 0.06);
}
.chart-title {
    color: #17211d;
    font-weight: 800;
    font-size: 1.05rem;
    margin-bottom: 2px;
}
.chart-subtitle {
    color: #607066;
    font-size: 0.86rem;
    margin-bottom: 14px;
}
.bar-row {
    display: grid;
    grid-template-columns: minmax(180px, 31%) 1fr;
    gap: 12px;
    align-items: center;
    margin: 10px 0;
}
.bar-label {
    color: #17211d;
    font-weight: 650;
    font-size: 0.9rem;
    line-height: 1.25;
}
.bar-track {
    position: relative;
    min-height: 30px;
    background: rgba(23, 75, 63, 0.08);
    border-radius: 999px;
    overflow: hidden;
}
.bar-fill {
    height: 100%;
    min-height: 30px;
    border-radius: 999px;
}
.bar-value {
    position: absolute;
    right: 11px;
    top: 50%;
    transform: translateY(-50%);
    color: #17211d;
    font-weight: 800;
    font-size: 0.86rem;
    text-shadow: 0 1px 0 rgba(255, 252, 245, 0.75);
}
@media (max-width: 760px) {
    .bar-row {
        grid-template-columns: 1fr;
        gap: 6px;
    }
}
</style>
""",
        unsafe_allow_html=True,
    )

    data_path = ROOT / "data" / "list_of_ibrd_loans_indonesia.csv"
    df, enriched_df, summary, loan_type_profile = load_visual_data(data_path)

    valid_efficiency = enriched_df["efficiency_clean"].dropna()
    low_eff_share = float((valid_efficiency < 0.8).mean()) if len(valid_efficiency) else 0.0
    disbursement_rate = safe_ratio(
        summary["disbursed_amount_us"],
        summary["original_principal_amount_us"],
    )
    outstanding_share = safe_ratio(
        summary["due_to_ibrd_us"],
        summary["repaid_to_ibrd_us"] + summary["due_to_ibrd_us"],
    )

    st.title("Visual Insights Sederhana")

    metric1, metric2, metric3, metric4 = st.columns(4)
    metric1.metric("Jumlah Pinjaman", f"{len(df):,}")
    metric2.metric("Dana Disetujui", compact_metric_usd(summary["original_principal_amount_us"]))
    metric3.metric("Sudah Cair", f"{disbursement_rate:.1%}")
    metric4.metric("Masih Outstanding", f"{outstanding_share:.1%}")

    st.divider()
    st.header("1. Berapa dana yang disetujui, cair, dan masih menjadi kewajiban?")

    portfolio_totals = pd.DataFrame(
        {
            "Kategori": ["Dana disetujui", "Dana sudah cair", "Sudah dibayar ke IBRD", "Masih harus dibayar"],
            "Nilai": [
                summary["original_principal_amount_us"],
                summary["disbursed_amount_us"],
                summary["repaid_to_ibrd_us"],
                summary["due_to_ibrd_us"],
            ],
        }
    )
    simple_horizontal_bar(
        portfolio_totals,
        "Nilai",
        "Kategori",
        "Ringkasan Nilai Portofolio",
        "Nilai dalam USD",
        color="#2e7d73",
    )
    st.success(
        f"Insight sederhana: dari total dana disetujui {format_usd(summary['original_principal_amount_us'])}, "
        f"yang sudah cair sekitar {format_usd(summary['disbursed_amount_us'])}. "
        f"Outstanding ke IBRD masih sekitar {format_usd(summary['due_to_ibrd_us'])}."
    )

    st.divider()
    st.header("2. Proyek mana yang penyerapan dananya masih rendah?")

    low_eff_projects = (
        enriched_df[
            (enriched_df["efficiency_clean"].notna())
            & (enriched_df["original_principal_amount_us"] >= 50_000_000)
            & (enriched_df["efficiency_clean"] < 0.8)
        ][
            [
                "project_name",
                "original_principal_amount_us",
                "disbursed_amount_us",
                "efficiency_clean",
            ]
        ]
        .sort_values(["efficiency_clean", "original_principal_amount_us"], ascending=[True, False])
        .head(10)
        .copy()
    )
    low_eff_projects = low_eff_projects.sort_values("original_principal_amount_us", ascending=False)
    low_eff_projects["Project"] = low_eff_projects["project_name"].apply(shorten_name)
    low_eff_projects["gap_not_disbursed"] = (
        low_eff_projects["original_principal_amount_us"] - low_eff_projects["disbursed_amount_us"]
    )

    simple_horizontal_bar(
        low_eff_projects,
        "gap_not_disbursed",
        "Project",
        "Dana yang Belum Terserap pada Proyek Efisiensi Rendah",
        "Semua proyek di daftar ini efisiensinya 0.0%, jadi grafik fokus pada nilai dana yang belum cair.",
        color="#c95f3f",
    )

    st.info(
        "Cara baca: makin panjang bar, makin besar dana yang sudah disetujui tetapi belum tercatat cair. "
        "Karena semua proyek di daftar ini punya efisiensi 0.0%, tabel dibuat sebagai watchlist sederhana."
    )

    low_eff_table = low_eff_projects.rename(
        columns={
            "project_name": "Nama Proyek",
            "original_principal_amount_us": "Dana Disetujui",
            "disbursed_amount_us": "Dana Cair",
            "gap_not_disbursed": "Belum Cair",
            "efficiency_clean": "Efisiensi",
        }
    )[["Nama Proyek", "Dana Disetujui", "Dana Cair", "Belum Cair", "Efisiensi"]]
    low_eff_table["Status"] = low_eff_table["Efisiensi"].apply(
        lambda _: add_status_badge("Belum terserap", "danger")
    )
    low_eff_table = low_eff_table[
        ["Nama Proyek", "Dana Disetujui", "Dana Cair", "Belum Cair", "Efisiensi", "Status"]
    ]
    display_table(
        make_clean_table(
            low_eff_table,
            money_cols=["Dana Disetujui", "Dana Cair", "Belum Cair"],
            percent_cols=["Efisiensi"],
        )
    )
    st.success(
        f"Insight sederhana: {low_eff_share:.1%} proyek valid punya efisiensi di bawah 80%. "
        "Artinya, ada proyek yang dananya sudah disetujui tetapi belum banyak dicairkan."
    )

    st.divider()
    st.header("3. Loan type mana yang paling mudah dipahami?")

    loan_explanation_table = loan_type_profile[["loan_type"]].copy()
    loan_explanation_table["Kode"] = loan_explanation_table["loan_type"]
    loan_explanation_table["Nama Loan Type"] = loan_explanation_table["loan_type"].map(
        lambda x: LOAN_TYPE_EXPLANATIONS.get(x, {}).get("official", "Unknown")
    )
    loan_explanation_table["Arti Sederhana"] = loan_explanation_table["loan_type"].map(
        lambda x: LOAN_TYPE_SIMPLE.get(x, "Jenis pinjaman lain.")
    )
    loan_explanation_table = loan_explanation_table[["Kode", "Nama Loan Type", "Arti Sederhana"]]
    display_table(loan_explanation_table)

    loan_metric_table = loan_type_profile.copy()
    loan_metric_table["Kode"] = loan_metric_table["loan_type"]
    loan_metric_table = loan_metric_table.rename(
        columns={
            "total_projects": "Jumlah Pinjaman",
            "avg_efficiency": "Rata-rata Efisiensi",
            "avg_risk_score": "Rata-rata Risiko",
        }
    )[
        [
            "Kode",
            "Jumlah Pinjaman",
            "Rata-rata Efisiensi",
            "Rata-rata Risiko",
        ]
    ]
    display_table(
        make_clean_table(
            loan_metric_table,
            percent_cols=["Rata-rata Efisiensi", "Rata-rata Risiko"],
        )
    )

    loan_chart = loan_type_profile.rename(columns={"loan_type": "Loan Type"}).copy()
    simple_horizontal_bar(
        loan_chart,
        "avg_efficiency",
        "Loan Type",
        "Rata-rata Efisiensi per Loan Type",
        "Rata-rata efisiensi",
        color="#476f9f",
        is_percent=True,
    )
    st.success(
        "Insight sederhana: loan type adalah jenis/struktur pinjaman. "
        "Di data ini, SCPD dan NPL terlihat paling tinggi efisiensinya, sedangkan SCL paling rendah."
    )
    st.info(
        "Catatan beginner: angka risiko FSL terlihat paling tinggi karena banyak pinjaman aktif/outstanding berada di kelompok FSL. "
        "Loan type lain banyak yang sudah lunas atau outstanding-nya kecil, jadi rata-rata risikonya terlihat mendekati 0."
    )

    st.divider()
    st.header("4. Sektor apa yang paling banyak menerima komitmen dana?")

    sector_profile = (
        enriched_df.groupby("sector_inferred", as_index=False)
        .agg(
            total_commitment=("original_principal_amount_us", "sum"),
            total_projects=("loan_number", "count"),
        )
        .sort_values("total_commitment", ascending=False)
    )
    sector_profile["Penjelasan"] = sector_profile["sector_inferred"].map(SECTOR_EXPLANATIONS)

    sector_chart = sector_profile.head(10).rename(columns={"sector_inferred": "Sektor"})
    simple_horizontal_bar(
        sector_chart,
        "total_commitment",
        "Sektor",
        "Top Sektor Berdasarkan Dana Disetujui",
        "Total dana disetujui",
        color="#5f927f",
    )

    sector_table = sector_profile.rename(
        columns={
            "sector_inferred": "Sektor",
            "total_commitment": "Dana Disetujui",
            "total_projects": "Jumlah Proyek",
        }
    )[["Sektor", "Penjelasan", "Jumlah Proyek", "Dana Disetujui"]]
    display_table(make_clean_table(sector_table, money_cols=["Dana Disetujui"]))
    st.success(
        "Insight sederhana: sektor terbesar adalah Other / Mixed dan Finance & Governance. "
        "Other / Mixed bukan berarti salah; itu berarti nama proyeknya terlalu umum atau gabungan beberapa topik."
    )
    st.warning(
        "Catatan penting: sektor di halaman ini dibuat dari kata kunci di nama proyek, bukan label resmi World Bank. "
        "Jadi anggap ini sebagai pengelompokan sederhana untuk belajar membaca data."
    )

    st.divider()
    st.header("5. Proyek mana yang perlu dipantau dari sisi outstanding debt?")

    risk_projects = (
        enriched_df[enriched_df["risk_score"].notna()]
        .sort_values(["risk_score", "due_to_ibrd_us"], ascending=False)
        .head(10)
        .copy()
    )
    risk_projects["Project"] = risk_projects["project_name"].apply(shorten_name)
    simple_horizontal_bar(
        risk_projects.sort_values("due_to_ibrd_us", ascending=False).head(10),
        "due_to_ibrd_us",
        "Project",
        "10 Proyek dengan Outstanding Debt Terbesar",
        "Masih harus dibayar",
        color="#b8573d",
    )
    risk_table = risk_projects.rename(
        columns={
            "project_name": "Nama Proyek",
            "loan_type": "Loan Type",
            "due_to_ibrd_us": "Masih Harus Dibayar",
            "repaid_to_ibrd_us": "Sudah Dibayar",
            "risk_score": "Risk Score",
            "efficiency_clean": "Efisiensi",
        }
    )[
        [
            "Nama Proyek",
            "Loan Type",
            "Masih Harus Dibayar",
            "Sudah Dibayar",
            "Risk Score",
            "Efisiensi",
        ]
    ]
    display_table(
        make_clean_table(
            risk_table,
            money_cols=["Masih Harus Dibayar", "Sudah Dibayar"],
            percent_cols=["Risk Score", "Efisiensi"],
        )
    )
    st.success(
        "Insight sederhana: risk score tinggi berarti porsi utang yang masih outstanding masih besar. "
        "Tabel ini bisa dipakai sebagai watchlist awal, bukan keputusan final."
    )

    st.divider()
    st.header("6. Proyek mana yang masih punya dana belum cair paling besar?")

    undisbursed_projects = (
        enriched_df[enriched_df["undisbursed_amount"] > 0][
            ["project_name", "undisbursed_amount", "original_principal_amount_us"]
        ]
        .sort_values("undisbursed_amount", ascending=False)
        .head(10)
        .copy()
    )
    undisbursed_projects["Project"] = undisbursed_projects["project_name"].apply(shorten_name)
    simple_horizontal_bar(
        undisbursed_projects,
        "undisbursed_amount",
        "Project",
        "10 Proyek dengan Dana Belum Cair Terbesar",
        "Dana belum cair",
        color="#a97744",
    )
    st.success(
        f"Insight sederhana: total dana yang belum cair sekitar {format_usd(enriched_df['undisbursed_amount'].sum())}. "
        "Ini bisa berarti proyek masih berjalan, tertunda, atau proses pencairannya belum selesai."
    )
