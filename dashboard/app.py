from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analysis_utils import build_summary, load_loan_data
from src.dashboard_utils import (
    enrich_portfolio_frame,
    format_usd,
    format_usd_compact,
    safe_ratio,
)
from dashboard.page_modeling import render as render_modeling_page
from dashboard.page_visuals import render as render_visual_page


st.set_page_config(
    page_title="Indonesia Loan Analysis",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_theme():
    st.markdown(
        """
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,650;9..144,800&family=Plus+Jakarta+Sans:wght@400;500;700;800&display=swap');

:root {
    --ink: #17211d;
    --muted: #607066;
    --paper: #fff8ed;
    --sand: #f2dfbd;
    --forest: #174b3f;
    --teal: #2e7d73;
    --amber: #d68a2d;
    --clay: #b8573d;
}

.stApp {
    background:
        radial-gradient(circle at 12% 12%, rgba(214, 138, 45, 0.18), transparent 28rem),
        radial-gradient(circle at 88% 4%, rgba(46, 125, 115, 0.18), transparent 24rem),
        linear-gradient(145deg, #fff8ed 0%, #f6ebd7 48%, #edf4ec 100%);
    color: var(--ink);
    font-family: 'Plus Jakarta Sans', sans-serif;
}

h1, h2, h3 {
    font-family: 'Fraunces', Georgia, serif;
    letter-spacing: -0.03em;
    color: var(--forest);
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #123b34 0%, #1d5a4f 100%);
}

[data-testid="stSidebar"] * {
    color: #fff7e8 !important;
}

[data-testid="stMetric"] {
    background: rgba(255, 252, 245, 0.78);
    border: 1px solid rgba(23, 75, 63, 0.14);
    border-radius: 22px;
    padding: 18px 18px 16px;
    box-shadow: 0 18px 45px rgba(30, 50, 42, 0.08);
}

[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] *,
[data-testid="stMetricValue"],
[data-testid="stMetricDelta"] {
    color: var(--ink) !important;
}

[data-testid="stMetricValue"] {
    font-size: clamp(1.55rem, 2.2vw, 2rem) !important;
    overflow: visible !important;
    text-overflow: clip !important;
    white-space: nowrap !important;
}

[data-testid="stAlert"] *,
div[data-testid="stDataFrame"] * {
    color: var(--ink) !important;
}

.hero-card {
    border-radius: 30px;
    padding: 34px;
    background:
        linear-gradient(135deg, rgba(23, 75, 63, 0.95), rgba(46, 125, 115, 0.88)),
        radial-gradient(circle at 80% 20%, rgba(214, 138, 45, 0.35), transparent 18rem);
    color: #fff8ed;
    box-shadow: 0 24px 70px rgba(23, 75, 63, 0.28);
    margin-bottom: 22px;
}

.hero-card h1 {
    color: #fff8ed;
    font-size: clamp(2.25rem, 5vw, 4.6rem);
    line-height: 0.95;
    margin-bottom: 0.7rem;
}

.hero-card p {
    color: rgba(255, 248, 237, 0.9);
    font-size: 1.04rem;
    max-width: 840px;
}

.insight-card {
    background: rgba(255, 252, 245, 0.72);
    border: 1px solid rgba(23, 75, 63, 0.14);
    border-radius: 24px;
    padding: 22px 24px;
    min-height: 180px;
    box-shadow: 0 18px 45px rgba(30, 50, 42, 0.07);
}

.insight-card strong {
    color: var(--forest);
}

.callout {
    border-left: 6px solid var(--amber);
    background: rgba(255, 248, 237, 0.82);
    border-radius: 18px;
    padding: 18px 20px;
    margin: 18px 0;
}

div[data-testid="stDataFrame"] {
    border-radius: 18px;
    overflow: hidden;
}
</style>
""",
        unsafe_allow_html=True,
    )


@st.cache_data
def load_home_data(data_path: Path):
    df = load_loan_data(data_path)
    enriched = enrich_portfolio_frame(df)
    summary = build_summary(df)
    return df, enriched, summary


def compact_metric_usd(value: float) -> str:
    return format_usd_compact(value).replace("USD ", "$")


DATA_PATH = ROOT / "data" / "list_of_ibrd_loans_indonesia.csv"
df, enriched_df, summary = load_home_data(DATA_PATH)

valid_efficiency = enriched_df["efficiency_clean"].dropna()
low_eff_share = float((valid_efficiency < 0.8).mean()) if len(valid_efficiency) else 0.0
high_risk_share = float(enriched_df["high_risk"].mean()) if len(enriched_df) else 0.0
disbursement_rate = safe_ratio(summary["disbursed_amount_us"], summary["original_principal_amount_us"])
repayment_rate = safe_ratio(summary["repaid_to_ibrd_us"], summary["repaid_to_ibrd_us"] + summary["due_to_ibrd_us"])

st.sidebar.title("Navigation")
selected_page = st.sidebar.radio(
    "Go to page",
    ["Home", "Visual Insights", "Modeling"],
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
**Glossary**

- `Efficiency`: porsi dana yang sudah dicairkan dibanding dana yang disetujui
- `Risk score`: porsi kewajiban yang masih outstanding dibanding total repaid + due
- `Outstanding debt`: utang yang masih harus dibayar ke IBRD
"""
)

inject_theme()

if selected_page == "Home":
    st.markdown(
        """
<div class="hero-card">
    <h1>Analisis Pinjaman IBRD Indonesia</h1>
    <p>
        Dashboard sederhana untuk membaca dana pinjaman yang disetujui,
        dana yang sudah cair, dan utang yang masih outstanding.
    </p>
</div>
""",
        unsafe_allow_html=True,
    )

    st.markdown(
        """
<div class="callout">
    Gunakan halaman <strong>Visual Insights</strong> untuk melihat grafik yang sudah disederhanakan.
    Halaman <strong>Modeling</strong> berisi model machine learning sebagai tambahan, bukan bagian utama.
</div>
""",
        unsafe_allow_html=True,
    )

    metric1, metric2, metric3, metric4 = st.columns(4)
    metric1.metric("Jumlah Pinjaman", f"{len(df):,}")
    metric2.metric("Dana Disetujui", compact_metric_usd(summary["original_principal_amount_us"]))
    metric3.metric("Dana Sudah Cair", f"{disbursement_rate:.1%}")
    metric4.metric("Pembayaran Tercatat", f"{repayment_rate:.1%}")

    st.subheader("Ringkasan Sederhana")
    brief1, brief2 = st.columns([1.1, 0.9])
    with brief1:
        st.markdown(
            f"""
<div class="insight-card">
    <strong>Ukuran portofolio cukup besar.</strong><br>
    Total dana pinjaman yang disetujui sekitar
    <strong>{format_usd(summary["original_principal_amount_us"])}</strong>,
    dan yang masih outstanding ke IBRD sekitar <strong>{format_usd(summary["due_to_ibrd_us"])}</strong>.
    <br><br>
    <strong>Penyerapan dana belum merata.</strong><br>
    Sekitar <strong>{low_eff_share:.2%}</strong> proyek valid berada di bawah efisiensi 80%,
    jadi proyek-proyek itu perlu dipantau lebih dekat.
</div>
""",
            unsafe_allow_html=True,
        )
    with brief2:
        st.markdown(
            f"""
<div class="insight-card">
    <strong>Monitoring utang tetap penting.</strong><br>
    Sekitar <strong>{high_risk_share:.2%}</strong> proyek masuk kategori high risk,
    artinya porsi utang outstanding masih tinggi dibanding pembayaran yang sudah tercatat.
    <br><br>
    <strong>Yang perlu dilihat:</strong> proyek dengan efisiensi rendah, loan type,
    sektor terbesar, dan proyek dengan outstanding debt tinggi.
</div>
""",
            unsafe_allow_html=True,
        )

    st.subheader("Angka Penting")
    st.markdown(
        f"""
| Indikator | Nilai | Artinya |
|---|---:|---|
| Dana sudah cair | {format_usd(summary["disbursed_amount_us"])} | Dana yang sudah masuk ke proyek |
| Masih outstanding ke IBRD | {format_usd(summary["due_to_ibrd_us"])} | Utang yang masih perlu dibayar |
| Proyek efisiensi rendah | {low_eff_share:.2%} | Proyek yang penyerapan dananya masih rendah |
| Proyek high risk | {high_risk_share:.2%} | Proyek yang perlu dipantau dari sisi utang |
"""
    )

    st.subheader("Isi Setiap Halaman")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            """
**Visual Insights**

- Grafik ringkas dan mudah dibaca
- Tabel dengan nama kolom yang jelas
- Penjelasan loan type dan sektor
- Cocok untuk presentasi beginner
"""
        )
    with col2:
        st.markdown(
            """
**Modeling**

- Bagian tambahan untuk machine learning
- Menampilkan hasil model dan contoh prediksi
- Tidak wajib dibahas terlalu dalam jika fokus presentasi masih visual insight
"""
        )

    st.subheader("Catatan Data")
    st.warning(
        "Kolom `currency_of_commitment` pada dataset Indonesia ini kosong seluruhnya. Karena itu, analisis visual difokuskan pada efisiensi proyek, outstanding debt, pembatalan, undisbursed funds, dan pola loan type yang memang bisa dibaca dengan kuat dari data yang tersedia."
    )
elif selected_page == "Visual Insights":
    render_visual_page()
else:
    render_modeling_page()
