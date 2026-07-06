from pathlib import Path
import json
import shutil

import joblib
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

SOURCE_TRANSACTIONS_PATH = PROJECT_ROOT / "week2 submit" / "preprocessed_feature_engineered_transactions.csv"
SOURCE_SANCTIONS_PATH = PROJECT_ROOT / "week2 submit" / "sanctions_name_matching_results.csv"
SOURCE_MODEL_DIR = PROJECT_ROOT / "week3" / "model_artifacts"

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

DATA_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

MODEL_FEATURES = [
    "From Bank",
    "To Bank",
    "Amount Received",
    "Amount Paid",
    "High Amount Flag",
    "Amount Received Capped",
    "Amount Paid Capped",
    "Hour",
    "Is Weekend",
    "Transaction Gap Minutes",
    "Sender Transaction Count",
    "Average Transaction Amount",
    "Maximum Transaction Amount",
    "Amount Standard Deviation",
    "Average Transaction Gap Minutes",
    "Receiver Transaction Count",
    "Same Bank Transfer",
    "Cross Currency",
    "Receiving Currency Encoded",
    "Payment Currency Encoded",
    "Payment Format Encoded",
    "Day of Week Encoded",
]

DISPLAY_COLUMNS = [
    "Timestamp",
    "From Bank",
    "Account",
    "To Bank",
    "Account.1",
    "Amount Received",
    "Receiving Currency",
    "Amount Paid",
    "Payment Currency",
    "Payment Format",
    "Day of Week",
    "Is Laundering",
]

NETWORK_COLUMNS = [
    "From Bank",
    "Account",
    "To Bank",
    "Account.1",
    "Amount Paid",
    "Payment Currency",
    "Payment Format",
    "Is Laundering",
]

TARGET_COLUMN = "Is Laundering"
RANDOM_STATE = 42
NORMAL_SAMPLE_SIZE = 35000
CHUNKSIZE = 250000


MODEL_PERFORMANCE = pd.DataFrame(
    [
        {
            "Model": "Random Forest",
            "Accuracy": 0.984674,
            "Precision": 0.044797,
            "Recall": 0.690821,
            "F1 Score": 0.084137,
            "ROC-AUC": 0.971241,
            "PR-AUC": 0.136541,
        },
        {
            "Model": "XGBoost",
            "Accuracy": 0.888511,
            "Precision": 0.008705,
            "Recall": 0.960386,
            "F1 Score": 0.017253,
            "ROC-AUC": 0.983235,
            "PR-AUC": 0.278220,
        },
        {
            "Model": "Isolation Forest",
            "Accuracy": 0.997973,
            "Precision": 0.001946,
            "Recall": 0.001932,
            "F1 Score": 0.001939,
            "ROC-AUC": 0.739757,
            "PR-AUC": 0.002380,
        },
    ]
)

CONFUSION_MATRIX = pd.DataFrame(
    [
        {
            "Model": "Random Forest",
            "True Negative": 999387,
            "False Positive": 15246,
            "False Negative": 320,
            "True Positive": 715,
        },
        {
            "Model": "XGBoost",
            "True Negative": 901438,
            "False Positive": 113195,
            "False Negative": 41,
            "True Positive": 994,
        },
        {
            "Model": "Isolation Forest",
            "True Negative": 1013607,
            "False Positive": 1026,
            "False Negative": 1033,
            "True Positive": 2,
        },
    ]
)


def copy_required_files():
    if SOURCE_SANCTIONS_PATH.exists():
        shutil.copy2(SOURCE_SANCTIONS_PATH, DATA_DIR / "sanctions_name_matching_results.csv")

    for model_name in [
        "random_forest_model.joblib",
        "xgboost_model.joblib",
        "isolation_forest_model.joblib",
    ]:
        source_path = SOURCE_MODEL_DIR / model_name
        target_path = MODEL_DIR / model_name
        if source_path.exists():
            shutil.copy2(source_path, target_path)


def get_unique_columns(columns):
    unique_columns = []
    for column in columns:
        if column not in unique_columns:
            unique_columns.append(column)
    return unique_columns


def collect_summary_and_suspicious_transactions(columns_to_load):
    total_rows = 0
    laundering_rows = 0
    normal_rows = 0
    suspicious_chunks = []

    for chunk in pd.read_csv(
        SOURCE_TRANSACTIONS_PATH,
        usecols=columns_to_load,
        chunksize=CHUNKSIZE,
        dtype={"Account": "string", "Account.1": "string"},
    ):
        total_rows += len(chunk)
        laundering_rows += int((chunk[TARGET_COLUMN] == 1).sum())
        normal_rows += int((chunk[TARGET_COLUMN] == 0).sum())

        suspicious_chunk = chunk[chunk[TARGET_COLUMN] == 1]
        if len(suspicious_chunk) > 0:
            suspicious_chunks.append(suspicious_chunk)

    suspicious_transactions = pd.concat(suspicious_chunks, ignore_index=True)

    return {
        "total_rows": total_rows,
        "laundering_rows": laundering_rows,
        "normal_rows": normal_rows,
        "suspicious_transactions": suspicious_transactions,
    }


def sample_normal_transactions(columns_to_load, normal_sample_size):
    normal_count = 0

    for chunk in pd.read_csv(
        SOURCE_TRANSACTIONS_PATH,
        usecols=[TARGET_COLUMN],
        chunksize=CHUNKSIZE,
    ):
        normal_count += int((chunk[TARGET_COLUMN] == 0).sum())

    sample_size = min(normal_sample_size, normal_count)
    rng = np.random.default_rng(RANDOM_STATE)
    selected_positions = np.sort(rng.choice(normal_count, size=sample_size, replace=False))

    selected_set = set(selected_positions.tolist())
    normal_seen = 0
    normal_chunks = []

    for chunk in pd.read_csv(
        SOURCE_TRANSACTIONS_PATH,
        usecols=columns_to_load,
        chunksize=CHUNKSIZE,
        dtype={"Account": "string", "Account.1": "string"},
    ):
        normal_chunk = chunk[chunk[TARGET_COLUMN] == 0]
        positions = np.arange(normal_seen, normal_seen + len(normal_chunk))
        keep_mask = [position in selected_set for position in positions]
        if any(keep_mask):
            normal_chunks.append(normal_chunk.loc[keep_mask])
        normal_seen += len(normal_chunk)

    return pd.concat(normal_chunks, ignore_index=True)


def add_model_predictions(sample_df):
    random_forest_model = joblib.load(MODEL_DIR / "random_forest_model.joblib")
    xgboost_model = joblib.load(MODEL_DIR / "xgboost_model.joblib")
    isolation_forest_model = joblib.load(MODEL_DIR / "isolation_forest_model.joblib")

    missing_features = [feature for feature in MODEL_FEATURES if feature not in sample_df.columns]
    if missing_features:
        raise ValueError(f"Missing model features: {missing_features}")

    X_sample = sample_df[MODEL_FEATURES].astype("float32")

    rf_score = random_forest_model.predict_proba(X_sample)[:, 1]
    sample_df["Random Forest Probability"] = rf_score
    sample_df["Random Forest Prediction"] = (rf_score >= 0.50).astype("int8")

    xgb_score = xgboost_model.predict_proba(X_sample)[:, 1]
    sample_df["XGBoost Probability"] = xgb_score
    sample_df["XGBoost Prediction"] = (xgb_score >= 0.50).astype("int8")

    iso_raw_pred = isolation_forest_model.predict(X_sample)
    sample_df["Isolation Forest Prediction"] = (iso_raw_pred == -1).astype("int8")
    sample_df["Isolation Forest Score"] = -isolation_forest_model.decision_function(X_sample)

    return sample_df


def prepare_network_files(suspicious_transactions):
    network_data = suspicious_transactions[NETWORK_COLUMNS].copy()
    network_data["Source Account"] = (
        network_data["From Bank"].astype(str) + "_" + network_data["Account"].astype(str)
    )
    network_data["Target Account"] = (
        network_data["To Bank"].astype(str) + "_" + network_data["Account.1"].astype(str)
    )

    edge_summary = (
        network_data.groupby(["Source Account", "Target Account"], as_index=False)
        .agg(
            **{
                "Transaction Count": ("Amount Paid", "size"),
                "Total Amount Paid": ("Amount Paid", "sum"),
            }
        )
        .sort_values(["Transaction Count", "Total Amount Paid"], ascending=False)
        .reset_index(drop=True)
    )

    outgoing = edge_summary.groupby("Source Account")["Target Account"].count()
    incoming = edge_summary.groupby("Target Account")["Source Account"].count()

    all_entities = sorted(set(edge_summary["Source Account"]).union(set(edge_summary["Target Account"])))
    node_rows = []
    for entity in all_entities:
        out_count = int(outgoing.get(entity, 0))
        in_count = int(incoming.get(entity, 0))
        node_rows.append(
            {
                "Entity": entity,
                "Outgoing Connections": out_count,
                "Incoming Connections": in_count,
                "Total Connections": out_count + in_count,
            }
        )

    node_summary = (
        pd.DataFrame(node_rows)
        .sort_values("Total Connections", ascending=False)
        .reset_index(drop=True)
    )

    edge_summary.to_csv(DATA_DIR / "network_edges.csv", index=False)
    node_summary.to_csv(DATA_DIR / "network_nodes.csv", index=False)

    return edge_summary, node_summary


def write_summary(full_counts, sample_df, sanctions_df, edge_summary, node_summary):
    sanctions_status_counts = sanctions_df["Status"].value_counts().to_dict()

    summary = {
        "full_dataset": {
            "total_transactions": int(full_counts["total_rows"]),
            "normal_transactions": int(full_counts["normal_rows"]),
            "laundering_transactions": int(full_counts["laundering_rows"]),
            "original_laundering_rate": float(full_counts["laundering_rows"] / full_counts["total_rows"]),
        },
        "dashboard_sample": {
            "sample_rows": int(len(sample_df)),
            "normal_transactions": int((sample_df[TARGET_COLUMN] == 0).sum()),
            "laundering_transactions": int((sample_df[TARGET_COLUMN] == 1).sum()),
            "random_state": RANDOM_STATE,
            "sample_note": "Dashboard sample includes all labelled laundering transactions and a reproducible sample of normal transactions.",
        },
        "model_flags_in_sample": {
            "Random Forest": int(sample_df["Random Forest Prediction"].sum()),
            "XGBoost": int(sample_df["XGBoost Prediction"].sum()),
            "Isolation Forest": int(sample_df["Isolation Forest Prediction"].sum()),
        },
        "sanctions_screening": {
            "total_entities": int(len(sanctions_df)),
            "status_counts": {str(key): int(value) for key, value in sanctions_status_counts.items()},
        },
        "network": {
            "suspicious_transactions": int(full_counts["laundering_rows"]),
            "suspicious_entities": int(len(node_summary)),
            "network_edges": int(len(edge_summary)),
            "top_entity": str(node_summary.iloc[0]["Entity"]) if len(node_summary) else "",
            "top_entity_connections": int(node_summary.iloc[0]["Total Connections"]) if len(node_summary) else 0,
        },
        "model_features": MODEL_FEATURES,
    }

    with open(DATA_DIR / "dashboard_summary.json", "w") as file:
        json.dump(summary, file, indent=2)


def main():
    if not SOURCE_TRANSACTIONS_PATH.exists():
        raise FileNotFoundError(f"Processed transaction file not found: {SOURCE_TRANSACTIONS_PATH}")

    copy_required_files()

    columns_to_load = get_unique_columns(DISPLAY_COLUMNS + MODEL_FEATURES)

    print("Reading full dataset summary and suspicious transactions...")
    full_counts = collect_summary_and_suspicious_transactions(columns_to_load)
    suspicious_transactions = full_counts["suspicious_transactions"]

    print("Sampling normal transactions...")
    normal_sample = sample_normal_transactions(columns_to_load, NORMAL_SAMPLE_SIZE)

    print("Combining dashboard sample...")
    sample_df = pd.concat([suspicious_transactions, normal_sample], ignore_index=True)
    sample_df = sample_df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    print("Generating model predictions...")
    sample_df = add_model_predictions(sample_df)
    sample_df.to_csv(DATA_DIR / "dashboard_transactions_sample.csv", index=False)

    print("Saving model performance outputs...")
    MODEL_PERFORMANCE.to_csv(DATA_DIR / "model_performance.csv", index=False)
    CONFUSION_MATRIX.to_csv(DATA_DIR / "model_confusion_matrix.csv", index=False)

    print("Preparing network files...")
    edge_summary, node_summary = prepare_network_files(suspicious_transactions)

    print("Saving dashboard summary...")
    sanctions_df = pd.read_csv(DATA_DIR / "sanctions_name_matching_results.csv")
    write_summary(full_counts, sample_df, sanctions_df, edge_summary, node_summary)

    print("Dashboard data preparation complete.")
    print(f"Sample rows: {len(sample_df)}")
    print(f"Laundering rows in sample: {(sample_df[TARGET_COLUMN] == 1).sum()}")
    print(f"Normal rows in sample: {(sample_df[TARGET_COLUMN] == 0).sum()}")


if __name__ == "__main__":
    main()
