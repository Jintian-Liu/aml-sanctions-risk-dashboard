# AML & Sanctions Risk Intelligence Dashboard

This Streamlit dashboard is a prototype interface for the Deloitte Risk Advisory AML & Sanctions Compliance Risk Intelligence Platform project. It integrates the processed transaction dataset, saved machine learning models, sanctions name matching results, and suspicious entity network analysis completed in the earlier deliverables.

## Dashboard Sections

1. Executive Overview  
   Shows full-dataset statistics, dashboard sample statistics, model flags in the sample, sanctions review cases, and simple charts.

2. AML Risk Monitoring  
   Displays transaction records from the prepared dashboard sample with model predictions and model probability or anomaly score.

3. Model Performance  
   Presents the model performance metrics and confusion matrix outputs from the completed model comparison notebook.

4. Suspicious Entity Network  
   Displays a readable suspicious transaction network using labelled laundering transactions and account relationships.

5. Sanctions Screening  
   Uses the existing sanctions name matching results with search, status filtering, and similarity score filtering.

## Required Source Files for Regeneration

The dashboard can run from the prepared files already included in the `data/` and `models/` folders. The preparation script is only needed if the dashboard sample needs to be regenerated from the full local project files.

For regeneration, the preparation script expects the following completed project files to exist in the local Deloitte project folder structure:

- `week2 submit/preprocessed_feature_engineered_transactions.csv`
- `week2 submit/sanctions_name_matching_results.csv`
- `week3/model_artifacts/random_forest_model.joblib`
- `week3/model_artifacts/xgboost_model.joblib`
- `week3/model_artifacts/isolation_forest_model.joblib`

The full processed transaction file is large and is not loaded by the Streamlit app during normal use.

## Prepare Dashboard Data

Run the preparation script only when the dashboard data needs to be regenerated:

```bash
python prepare_dashboard_data.py
```

The script reads the processed transaction file in chunks, creates a dashboard sample, generates model predictions using the saved model artifacts, and writes smaller files into the `data/` folder.

Generated files include:

- `data/dashboard_transactions_sample.csv`
- `data/dashboard_summary.json`
- `data/model_performance.csv`
- `data/model_confusion_matrix.csv`
- `data/network_edges.csv`
- `data/network_nodes.csv`
- `data/sanctions_name_matching_results.csv`

## Run Locally

From this folder:

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the dashboard:

```bash
streamlit run app.py
```

## Deployment Notes

This is an internship project prototype, not a production AML system. The dashboard uses prepared CSV files and serialized model artifacts. It does not retrain models, rerun sanctions matching, or load the full 1.05 GB processed transaction file during normal dashboard use.

Before deploying to Streamlit Community Cloud, check the final size of the `data/` and `models/` folders. If the combined file size is too large for the deployment environment, the simplest practical alternative is to run the dashboard locally or deploy it in an environment that supports larger static data and model files.
