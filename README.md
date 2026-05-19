# Indonesia Sovereign Debt & Project Efficiency Analysis

This project aims to analyze Indonesia's World Bank (IBRD) loan portfolio to evaluate project efficiency, debt risk, and financial utilization.

## Problem Statement

Indonesia has a long history of using World Bank sovereign loans to fund infrastructure, public services, and development priorities. The core challenge is not only understanding how much debt has been committed, but also whether projects are efficiently utilizing funds and whether the repayment profile indicates rising financial risk.

This project answers three business questions:

1. How efficiently are IBRD loans being disbursed across Indonesia's project portfolio?
2. Which projects or loan structures carry the highest debt servicing risk?
3. What portfolio-level patterns can support better monitoring and policy prioritization?

## Dataset

- Source: World Bank IBRD loan portfolio extract
- Country focus: Indonesia
- Main file: `data/list_of_ibrd_loans_indonesia.csv`
- Supporting raw file: `data/list_of_ibrd_loans_04-26-2026.csv`
- Observations: 656 Indonesia loan records

## Methodology

The analysis follows a business-focused workflow:

1. Load Indonesia-specific IBRD loan data.
2. Clean column names into analysis-friendly format.
3. Standardize key financial fields into numeric types.
4. Build two main indicators:
   - `efficiency`: `disbursed_amount_us / original_principal_amount_us`
   - `risk_score`: `due_to_ibrd_us / (repaid_to_ibrd_us + due_to_ibrd_us)`
5. Perform exploratory data analysis on totals, efficiency distribution, loan type performance, and highest-risk projects.
6. Build three modeling tracks:
   - `low_efficiency` classification
   - `efficiency` regression
   - `high_risk` classification
7. Compare baseline and tree-based models.
8. Expose the key results through a Streamlit dashboard.

## Project Structure

```text
project/
|
|-- data/
|-- notebooks/
|-- src/
|-- dashboard/
`-- README.md
```

## Key Insights

1. Around 31.63% of valid projects have efficiency below 80%, which signals that a meaningful share of approved funding has not been translated into project execution.
2. `SCL` loans show the weakest average efficiency, while `NPL` and `SCPD` structures are much closer to full utilization.
3. The highest-risk projects are dominated by `FSL` loans, where several projects still have full outstanding balances and no repayment recorded yet.
4. Portfolio totals show large scale exposure: total original principal is about USD 70.95B, while outstanding due to IBRD remains about USD 22.48B.

## Business Impact

- Portfolio managers can use `efficiency` as an early warning signal for underutilized loans.
- Treasury and public finance stakeholders can use `risk_score` to identify loans needing closer repayment monitoring.
- Sector teams can compare loan structures to understand which financing instruments are delivering stronger utilization outcomes.
- The dashboard helps translate raw loan data into an executive-friendly monitoring view.

## Deliverables

- EDA notebook: `notebooks/indonesia_ibrd_analysis.ipynb`
- Legacy notebook archive: `notebooks/legacy_list_of_loans.ipynb`
- Reusable analysis helpers: `src/analysis_utils.py`
- Reusable modeling helpers: `src/modeling_utils.py`
- Streamlit dashboard: `dashboard/app.py`
- Environment dependencies: `requirements.txt`

## Modeling Scope

This project now includes three portfolio-oriented models:

1. `Low Efficiency Classification`
   - Goal: flag projects with `efficiency < 0.8`
   - Use case: early warning for underutilized loans
2. `Efficiency Regression`
   - Goal: estimate continuous project efficiency score
   - Use case: rank projects by expected utilization quality
3. `High Risk Classification`
   - Goal: flag loans with `risk_score > 0.5`
   - Use case: prioritize debt-monitoring attention

Model outputs in this project should be interpreted as portfolio analytics, not as a production-ready forecasting system. Several features reflect current loan lifecycle state, so the strongest models are best used for monitoring and triage rather than causal prediction.

## How To Run

Notebook:

```python
df = pd.read_csv("data/list_of_ibrd_loans_indonesia.csv")
```

Dashboard:

```bash
streamlit run dashboard/app.py
```
"# analysis-loans-indonesian-IBRD" 
