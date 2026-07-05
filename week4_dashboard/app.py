from pathlib import Path
import json

import networkx as nx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"

MODEL_OPTIONS = {
    "Random Forest": {
        "prediction": "Random Forest Prediction",
        "score": "Random Forest Probability",
        "score_label": "Random Forest Probability",
    },
    "XGBoost": {
        "prediction": "XGBoost Prediction",
        "score": "XGBoost Probability",
        "score_label": "XGBoost Probability",
    },
    "Isolation Forest": {
        "prediction": "Isolation Forest Prediction",
        "score": "Isolation Forest Score",
        "score_label": "Isolation Forest Score",
    },
}


st.set_page_config(
    page_title="AML & Sanctions Risk Intelligence Dashboard",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    h1, h2, h3 {
        color: #111111;
    }
    .small-note {
        color: #555555;
        font-size: 0.92rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def check_file(path):
    if not path.exists():
        st.error(f"Required file is missing: {path}")
        st.stop()


@st.cache_data
def load_transactions():
    path = DATA_DIR / "dashboard_transactions_sample.csv"
    check_file(path)
    return pd.read_csv(path)


@st.cache_data
def load_summary():
    path = DATA_DIR / "dashboard_summary.json"
    check_file(path)
    with open(path) as file:
        return json.load(file)


@st.cache_data
def load_model_performance():
    path = DATA_DIR / "model_performance.csv"
    check_file(path)
    return pd.read_csv(path)


@st.cache_data
def load_confusion_matrix():
    path = DATA_DIR / "model_confusion_matrix.csv"
    check_file(path)
    return pd.read_csv(path)


@st.cache_data
def load_network_data():
    edge_path = DATA_DIR / "network_edges.csv"
    node_path = DATA_DIR / "network_nodes.csv"
    check_file(edge_path)
    check_file(node_path)
    return pd.read_csv(edge_path), pd.read_csv(node_path)


@st.cache_data
def load_sanctions_results():
    path = DATA_DIR / "sanctions_name_matching_results.csv"
    check_file(path)
    sanctions = pd.read_csv(path)
    sanctions["Similarity Score"] = pd.to_numeric(
        sanctions["Similarity Score"], errors="coerce"
    )
    return sanctions.dropna(subset=["Similarity Score"])


def show_metric_cards(items):
    columns = st.columns(len(items))
    for column, item in zip(columns, items):
        label, value, help_text = item
        column.metric(label, value, help=help_text)


def format_number(value):
    return f"{int(value):,}"


def page_executive_overview(transactions, summary, sanctions):
    st.title("Executive Overview")
    st.write(
        "The dashboard uses the processed transaction sample, saved model outputs, "
        "sanctions screening results, and suspicious entity network files prepared for this prototype."
    )

    full_stats = summary["full_dataset"]
    sample_stats = summary["dashboard_sample"]
    model_flags = summary["model_flags_in_sample"]
    sanctions_counts = summary["sanctions_screening"]["status_counts"]
    sanctions_review_cases = sanctions_counts.get("High Risk Match", 0) + sanctions_counts.get("Review Required", 0)

    show_metric_cards(
        [
            (
                "Total Transactions",
                format_number(full_stats["total_transactions"]),
                "Full processed dataset",
            ),
            (
                "Laundering Transactions",
                format_number(full_stats["laundering_transactions"]),
                "Full processed dataset",
            ),
            (
                "Original Laundering Rate",
                f"{full_stats['original_laundering_rate']:.4%}",
                "Calculated from the full processed dataset",
            ),
            (
                "Dashboard Sample Rows",
                format_number(sample_stats["sample_rows"]),
                "Prepared sample used for dashboard views",
            ),
            (
                "Sanctions Review Cases",
                format_number(sanctions_review_cases),
                "High Risk Match plus Review Required",
            ),
        ]
    )

    st.markdown(
        '<div class="small-note">Full-dataset statistics are based on the complete processed transaction file. '
        "Dashboard sample statistics come from the prepared demonstration sample.</div>",
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)

    class_df = pd.DataFrame(
        {
            "Class": ["Normal", "Laundering"],
            "Count": [
                full_stats["normal_transactions"],
                full_stats["laundering_transactions"],
            ],
        }
    )
    col1.plotly_chart(
        px.bar(
            class_df,
            x="Class",
            y="Count",
            title="Original Class Distribution",
            text_auto=True,
        ),
        use_container_width=True,
    )

    model_flag_df = pd.DataFrame(
        {
            "Model": list(model_flags.keys()),
            "Flagged Transactions": list(model_flags.values()),
        }
    )
    col2.plotly_chart(
        px.bar(
            model_flag_df,
            x="Model",
            y="Flagged Transactions",
            title="Model Flags in Dashboard Sample",
            text_auto=True,
        ),
        use_container_width=True,
    )

    col3, col4 = st.columns(2)
    col3.plotly_chart(
        px.histogram(
            transactions,
            x="Amount Paid",
            nbins=40,
            title="Transaction Amount Distribution in Dashboard Sample",
        ),
        use_container_width=True,
    )

    suspicious_sample = transactions[transactions["Is Laundering"] == 1]
    payment_format = (
        suspicious_sample["Payment Format"].value_counts().reset_index()
    )
    payment_format.columns = ["Payment Format", "Count"]
    col4.plotly_chart(
        px.bar(
            payment_format,
            x="Payment Format",
            y="Count",
            title="Payment Format Distribution for Labelled Suspicious Transactions",
            text_auto=True,
        ),
        use_container_width=True,
    )


def filter_transactions(transactions, model_name):
    model_config = MODEL_OPTIONS[model_name]
    prediction_col = model_config["prediction"]

    filtered = transactions.copy()

    col1, col2, col3 = st.columns(3)
    prediction_filter = col1.selectbox(
        "Model prediction",
        ["All", "Flagged (1)", "Not flagged (0)"],
    )
    actual_filter = col2.selectbox(
        "Actual Is Laundering label",
        ["All", "1", "0"],
    )
    payment_format_filter = col3.multiselect(
        "Payment format",
        sorted(filtered["Payment Format"].dropna().unique().tolist()),
    )

    col4, col5, col6 = st.columns(3)
    payment_currency_filter = col4.multiselect(
        "Payment currency",
        sorted(filtered["Payment Currency"].dropna().unique().tolist()),
    )
    from_bank_filter = col5.multiselect(
        "Sending bank",
        sorted(filtered["From Bank"].dropna().unique().tolist())[:200],
        help="First 200 bank values are shown for readability.",
    )
    to_bank_filter = col6.multiselect(
        "Receiving bank",
        sorted(filtered["To Bank"].dropna().unique().tolist())[:200],
        help="First 200 bank values are shown for readability.",
    )

    if prediction_filter == "Flagged (1)":
        filtered = filtered[filtered[prediction_col] == 1]
    elif prediction_filter == "Not flagged (0)":
        filtered = filtered[filtered[prediction_col] == 0]

    if actual_filter != "All":
        filtered = filtered[filtered["Is Laundering"] == int(actual_filter)]

    if payment_format_filter:
        filtered = filtered[filtered["Payment Format"].isin(payment_format_filter)]
    if payment_currency_filter:
        filtered = filtered[filtered["Payment Currency"].isin(payment_currency_filter)]
    if from_bank_filter:
        filtered = filtered[filtered["From Bank"].isin(from_bank_filter)]
    if to_bank_filter:
        filtered = filtered[filtered["To Bank"].isin(to_bank_filter)]

    return filtered


def page_aml_risk_monitoring(transactions):
    st.title("AML Risk Monitoring")
    st.write(
        "The table uses the prepared dashboard sample and prediction outputs generated from the saved model artifacts."
    )

    model_name = st.selectbox("Select model output", list(MODEL_OPTIONS.keys()))
    model_config = MODEL_OPTIONS[model_name]

    filtered = filter_transactions(transactions, model_name)

    prediction_col = model_config["prediction"]
    score_col = model_config["score"]
    score_label = model_config["score_label"]

    show_metric_cards(
        [
            ("Filtered Records", format_number(len(filtered)), "Rows after current filters"),
            (
                "Model-Flagged Records",
                format_number(filtered[prediction_col].sum()) if len(filtered) else "0",
                "Prediction value equal to 1",
            ),
            (
                "Labelled Laundering Records",
                format_number(filtered["Is Laundering"].sum()) if len(filtered) else "0",
                "Actual label in the dashboard sample",
            ),
        ]
    )

    display_columns = [
        "Timestamp",
        "From Bank",
        "Account",
        "To Bank",
        "Account.1",
        "Amount Paid",
        "Payment Currency",
        "Payment Format",
        "Is Laundering",
        prediction_col,
        score_col,
    ]

    display_df = filtered[display_columns].rename(
        columns={
            prediction_col: "Selected Model Prediction",
            score_col: score_label,
        }
    )

    st.dataframe(display_df.head(1000), use_container_width=True, height=480)
    st.caption("The table is limited to the first 1,000 filtered rows for dashboard readability.")


def page_model_performance(model_performance, confusion_matrix):
    st.title("Model Performance")
    st.write(
        "The values below come from the completed model performance comparison notebook. "
        "They are not recalculated from the dashboard sample."
    )

    st.subheader("Model Comparison Table")
    st.dataframe(model_performance, use_container_width=True)

    col1, col2 = st.columns(2)
    col1.plotly_chart(
        px.bar(
            model_performance,
            x="Model",
            y=["Precision", "Recall", "F1 Score"],
            barmode="group",
            title="Precision, Recall, and F1 Score",
        ),
        use_container_width=True,
    )
    col2.plotly_chart(
        px.bar(
            model_performance,
            x="Model",
            y=["ROC-AUC", "PR-AUC"],
            barmode="group",
            title="ROC-AUC and PR-AUC",
        ),
        use_container_width=True,
    )

    st.subheader("Confusion Matrix Outputs")
    st.dataframe(confusion_matrix, use_container_width=True)

    selected_model = st.selectbox(
        "View one model confusion matrix",
        confusion_matrix["Model"].tolist(),
    )
    row = confusion_matrix[confusion_matrix["Model"] == selected_model].iloc[0]
    matrix = pd.DataFrame(
        [
            [row["True Negative"], row["False Positive"]],
            [row["False Negative"], row["True Positive"]],
        ],
        index=["Actual 0", "Actual 1"],
        columns=["Predicted 0", "Predicted 1"],
    )
    st.dataframe(matrix, use_container_width=True)


def build_network_figure(edges, nodes, key_entity_count, max_connections_per_entity):
    key_entities = nodes.head(key_entity_count)["Entity"].tolist()
    selected_edges = []

    for entity in key_entities:
        outgoing = edges[edges["Source Account"] == entity].sort_values(
            ["Transaction Count", "Total Amount Paid"], ascending=False
        ).head(max_connections_per_entity)
        incoming = edges[edges["Target Account"] == entity].sort_values(
            ["Transaction Count", "Total Amount Paid"], ascending=False
        ).head(max_connections_per_entity)
        selected_edges.append(outgoing)
        selected_edges.append(incoming)

    visual_edges = pd.concat(selected_edges, ignore_index=True).drop_duplicates()

    graph = nx.DiGraph()
    for _, row in visual_edges.iterrows():
        graph.add_edge(
            row["Source Account"],
            row["Target Account"],
            transaction_count=row["Transaction Count"],
            total_amount_paid=row["Total Amount Paid"],
        )

    key_graph_entities = [entity for entity in key_entities if entity in graph.nodes()]

    positions = {}
    key_angles = {}
    for index, entity in enumerate(key_graph_entities):
        angle = 2 * np.pi * index / max(len(key_graph_entities), 1)
        key_angles[entity] = angle
        positions[entity] = (1.25 * np.cos(angle), 1.25 * np.sin(angle))

    neighbour_groups = {entity: [] for entity in key_graph_entities}
    for node in graph.nodes():
        if node not in key_graph_entities:
            connected_keys = [
                entity
                for entity in key_graph_entities
                if graph.has_edge(entity, node) or graph.has_edge(node, entity)
            ]
            if connected_keys:
                neighbour_groups[connected_keys[0]].append(node)

    for entity, neighbours in neighbour_groups.items():
        base_angle = key_angles[entity]
        total_neighbours = len(neighbours)
        for index, node in enumerate(neighbours):
            offset = 0 if total_neighbours == 1 else (index - (total_neighbours - 1) / 2) * 0.16
            angle = base_angle + offset
            radius = 2.55 + 0.12 * (index % 2)
            positions[node] = (radius * np.cos(angle), radius * np.sin(angle))

    edge_x = []
    edge_y = []
    for source, target in graph.edges():
        x0, y0 = positions[source]
        x1, y1 = positions[target]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    node_x = []
    node_y = []
    node_text = []
    node_size = []
    for node in graph.nodes():
        x, y = positions[node]
        node_x.append(x)
        node_y.append(y)
        degree_value = graph.degree(node)
        node_text.append(f"{node}<br>Total connections in visual graph: {degree_value}")
        node_size.append(24 if node in key_graph_entities else 12)

    label_x = []
    label_y = []
    label_text = []
    for node in key_graph_entities:
        x, y = positions[node]
        label_x.append(x)
        label_y.append(y)
        label_text.append(node)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            line=dict(width=1, color="rgba(120,120,120,0.55)"),
            hoverinfo="none",
            mode="lines",
            name="Relationships",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers",
            marker=dict(
                size=node_size,
                color="white",
                line=dict(color="black", width=1),
            ),
            text=node_text,
            hoverinfo="text",
            name="Entities",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=label_x,
            y=label_y,
            mode="text",
            text=label_text,
            textfont=dict(size=11, color="black"),
            hoverinfo="none",
            showlegend=False,
        )
    )
    fig.update_layout(
        title="Suspicious Transaction Network: Key Entities and Direct Connections",
        showlegend=False,
        height=650,
        margin=dict(l=20, r=20, t=60, b=20),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        plot_bgcolor="white",
        paper_bgcolor="white",
    )

    return fig, visual_edges, len(graph.nodes()), len(graph.edges())


def page_suspicious_network(summary):
    st.title("Suspicious Entity Network")
    st.write(
        "The network is based on transactions labelled as laundering. Accounts are represented as nodes, "
        "and suspicious transaction relationships are represented as directed edges."
    )

    edges, nodes = load_network_data()
    network_summary = summary["network"]

    show_metric_cards(
        [
            ("Suspicious Transactions", format_number(network_summary["suspicious_transactions"]), "Labelled laundering transactions"),
            ("Suspicious Entities", format_number(network_summary["suspicious_entities"]), "Account nodes in the network"),
            ("Network Edges", format_number(network_summary["network_edges"]), "Grouped account relationships"),
        ]
    )

    col1, col2 = st.columns(2)
    key_count = col1.slider("Key entities to label", 5, 12, 8)
    max_connections = col2.slider("Direct connections per key entity", 2, 6, 4)

    fig, visual_edges, visual_nodes, visual_edge_count = build_network_figure(
        edges,
        nodes,
        key_count,
        max_connections,
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Displayed network contains {visual_nodes} entities and {visual_edge_count} edges.")

    st.subheader("Key Suspicious Entities")
    st.dataframe(nodes.head(10), use_container_width=True)

    st.subheader("Displayed Transaction Relationships")
    st.dataframe(visual_edges.head(200), use_container_width=True)


def page_sanctions_screening(sanctions):
    st.title("Sanctions Screening")
    st.write(
        "The page uses the existing sanctions name matching results. Matching is not rerun when the dashboard starts."
    )

    status_counts = sanctions["Status"].value_counts().reset_index()
    status_counts.columns = ["Status", "Count"]

    col1, col2 = st.columns(2)
    col1.plotly_chart(
        px.bar(status_counts, x="Status", y="Count", title="Sanctions Screening Status Counts", text_auto=True),
        use_container_width=True,
    )
    col2.plotly_chart(
        px.histogram(sanctions, x="Similarity Score", nbins=30, title="Similarity Score Distribution"),
        use_container_width=True,
    )

    search_text = st.text_input("Search Entity Name")
    status_filter = st.multiselect(
        "Status",
        sorted(sanctions["Status"].dropna().unique().tolist()),
        default=sorted(sanctions["Status"].dropna().unique().tolist()),
    )
    score_min = float(sanctions["Similarity Score"].min())
    score_max = float(sanctions["Similarity Score"].max())
    min_score, max_score = st.slider(
        "Similarity score range",
        min_value=score_min,
        max_value=score_max,
        value=(score_min, score_max),
        step=0.01,
        format="%.2f",
    )

    filtered = sanctions.copy()
    if search_text:
        filtered = filtered[
            filtered["Entity Name"].str.contains(search_text, case=False, na=False)
        ]
    if status_filter:
        filtered = filtered[filtered["Status"].isin(status_filter)]
    filtered = filtered[
        (filtered["Similarity Score"] >= min_score)
        & (filtered["Similarity Score"] <= max_score)
    ]

    st.dataframe(filtered.head(1000), use_container_width=True, height=480)
    st.caption("The result table is limited to the first 1,000 filtered rows.")


def main():
    st.sidebar.title("Risk Intelligence Dashboard")
    page = st.sidebar.radio(
        "Select page",
        [
            "Executive Overview",
            "AML Risk Monitoring",
            "Model Performance",
            "Suspicious Entity Network",
            "Sanctions Screening",
        ],
    )

    transactions = load_transactions()
    summary = load_summary()

    if page == "Executive Overview":
        sanctions = load_sanctions_results()
        page_executive_overview(transactions, summary, sanctions)
    elif page == "AML Risk Monitoring":
        page_aml_risk_monitoring(transactions)
    elif page == "Model Performance":
        model_performance = load_model_performance()
        confusion_matrix = load_confusion_matrix()
        page_model_performance(model_performance, confusion_matrix)
    elif page == "Suspicious Entity Network":
        page_suspicious_network(summary)
    elif page == "Sanctions Screening":
        sanctions = load_sanctions_results()
        page_sanctions_screening(sanctions)


if __name__ == "__main__":
    main()
