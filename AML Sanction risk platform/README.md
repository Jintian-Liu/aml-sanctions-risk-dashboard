# AML & Sanctions Compliance Risk Intelligence Platform

Deloitte Risk Advisory virtual internship project covering AML transaction monitoring, sanctions name screening, machine learning risk detection, suspicious entity network analysis, and a Streamlit dashboard prototype.

## Project Overview

The project addresses a compliance review problem for a multinational banking context. Traditional AML monitoring can create large alert volumes, while sanctions screening requires structured review of uncertain name matches. The repository brings together the completed analytical workflow and the deployed dashboard prototype.

The work is an internship project prototype. It does not claim production readiness, regulatory certification, automated final decisions, or a tested operational reduction in false positives.

## Business Problem

The transaction dataset is highly imbalanced. Out of 5,078,345 original transactions, 5,177 were labelled as laundering, representing approximately 0.102% of the data. In this setting, accuracy alone is not enough for model selection because a model can appear accurate while missing labelled laundering cases.

Sanctions screening is a related but different review task. Name similarity results help identify records requiring further review, but they are not confirmed sanctions violations.

## Project Workflow

The project workflow progressed through the following stages:

1. Project charter, exploratory data analysis, data quality assessment, and AML risk typology framework
2. Data preprocessing, feature engineering, sanctions name matching, and stratified train/test split
3. Random Forest, XGBoost, and Isolation Forest model training, model performance comparison, false positive strategy, and suspicious entity network analysis
4. Streamlit dashboard integration, final client report, and executive presentation

## Repository Structure

```text
.
├── README.md
├── .gitignore
├── data/
│   └── README.md
├── docs/
│   ├── week1/
│   ├── week2/
│   ├── week3/
│   └── week4/
├── notebooks/
│   ├── week1/
│   ├── week2/
│   └── week3/
├── src/
│   └── sanctions_name_matching_module.py
└── week4_dashboard/
    ├── app.py
    ├── prepare_dashboard_data.py
    ├── requirements.txt
    ├── data/
    └── models/
```

The `week4_dashboard/` folder keeps the existing Streamlit deployment structure. It was not moved to avoid breaking the working dashboard paths.

## Data

The original IBM AML transaction file and the full processed dataset are excluded from GitHub because of file size.

Key dataset stages:

| Dataset stage | Records | Notes |
|---|---:|---|
| Original transaction dataset | 5,078,345 | 11 original variables |
| Labelled laundering records | 5,177 | Approximately 0.102% of original records |
| Processed dataset | 5,078,336 | 9 duplicate records removed, 30 columns |
| Training dataset | 4,062,668 | Stratified split |
| Testing dataset | 1,015,668 | Stratified split |
| Dashboard demonstration sample | 40,177 | 5,177 labelled laundering records and 35,000 normal records |

More detail is provided in `data/README.md`.

## AML Risk Analysis

The Week 1 work includes project scoping, exploratory data analysis, data quality assessment, and risk typology mapping. The EDA identified severe class imbalance and skewed transaction amount patterns. The data quality assessment found no missing values, and duplicate removal was handled during preprocessing.

The AML risk typology framework connected common risk patterns, such as structuring, layering, sanctions-related risk, and suspicious relationship patterns, to the later analytical workflow. The framework informed the analysis but not every typology was implemented as a standalone model feature.

## Feature Engineering

The preprocessing and feature engineering work created a model-ready transaction dataset with 30 columns. The modelling stage used 22 features, including transaction amount fields, capped amount fields, temporal features, sender and receiver behaviour features, same-bank and cross-currency indicators, and encoded categorical fields.

The full processed dataset is not included in this repository. It is created by:

`notebooks/week2/Preprocessing and Feature Engineering.ipynb`

## Sanctions Screening

The sanctions screening module standardised entity names and compared them with a 20-name project watchlist using similarity scoring.

Screening results:

| Status | Count |
|---|---:|
| No Match | 120,290 |
| Review Required | 45,741 |
| High Risk Match | 176 |

Thresholds:

- `High Risk Match`: similarity score greater than or equal to 95
- `Review Required`: similarity score from 85 to below 95
- `No Match`: similarity score below 85

These categories are similarity-based review outputs. They are not confirmed sanctions violations.

## Machine Learning Models

Three models were trained and serialized:

- Random Forest
- XGBoost
- Isolation Forest

The model artifacts used by the dashboard are stored in `week4_dashboard/models/`.

## Model Comparison

The completed model comparison used the test dataset of 1,015,668 records.

| Model | True Positives | False Positives | Recall | Precision |
|---|---:|---:|---:|---:|
| Random Forest | 715 | 15,246 | 0.690821 | 0.044797 |
| XGBoost | 994 | 113,195 | 0.960386 | 0.008705 |
| Isolation Forest | 2 | 1,026 | 0.001932 | 0.001946 |

Random Forest is the main practical prioritisation signal in the completed comparison. XGBoost achieved higher recall but produced a much larger false-positive volume at the tested threshold. Isolation Forest had high accuracy but performed poorly as a labelled laundering detection signal.

## Suspicious Entity Network

The network analysis used transactions where `Is Laundering = 1`. Sending and receiving accounts were represented as nodes, and directed transaction relationships were represented as edges.

Network outputs:

- Suspicious transactions: 5,177
- Suspicious entities: 6,357
- Grouped edges: 4,936
- Weakly connected components: 1,843

Network relationships support review context. They do not prove criminal relationships.

## Streamlit Dashboard

The dashboard is located in `week4_dashboard/` and contains five pages:

- Executive Overview
- AML Risk Monitoring
- Model Performance
- Suspicious Entity Network
- Sanctions Screening

The dashboard loads prepared CSV files and saved model outputs. It does not load the full 1.05 GB processed dataset during normal use.

## How to Run Locally

From the repository root:

```bash
cd week4_dashboard
pip install -r requirements.txt
streamlit run app.py
```

The dashboard uses the prepared files already stored in `week4_dashboard/data/` and `week4_dashboard/models/`.

To regenerate the dashboard data from the full local project files, run:

```bash
cd week4_dashboard
python prepare_dashboard_data.py
```

The regeneration script expects the full processed dataset and model artifacts to be available locally in the same project layout used during the internship. The full raw and processed transaction datasets are intentionally excluded from this repository.

## Project Limitations

- The dashboard is a prototype demonstration interface, not a production banking platform.
- Model predictions are not confirmed money laundering decisions.
- Sanctions matches are similarity-based review categories, not confirmed sanctions violations.
- Network links provide context for review and do not prove criminal relationships.
- False positive reduction recommendations were developed as a strategy framework. No production threshold optimisation or operational reduction percentage was tested.
- Human analyst review remains part of the proposed compliance process.

## References

- Kaggle. IBM Transactions for Anti-Money Laundering (AML). https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml
- U.S. Department of the Treasury, Office of Foreign Assets Control. Sanctions Search. https://sanctionssearch.ofac.treas.gov/
- European Union. EU Sanctions Tracker. https://data.europa.eu/apps/eusanctionstracker/
- Financial Action Task Force. FATF Terrorist Financing Typologies Report. https://www.fatf-gafi.org/en/publications/Methodsandtrends/Fatfterroristfinancingtypologiesreport.html
- Financial Action Task Force. FATF Recommendations. https://www.fatf-gafi.org/publications/fatfrecommendations/documents/fatf-recommendations.html
- Sanctions Lawyers. OFAC Sanctions Compliance Guidance. https://sanctionslawyers.net/blog-en/ofac-compliance-guide/
- Anti-Money-Laundering.eu. EU Sixth Anti-Money Laundering Directive (6AMLD). https://anti-money-laundering.eu/6thamld/

