# Data Documentation

## Original Transaction Dataset

The project uses the IBM AML Simulator Dataset as the main transaction dataset.

- Original transaction records: 5,078,345
- Original variables: 11
- Labelled laundering transactions: 5,177
- Original laundering rate: approximately 0.102%

The full raw transaction file is not stored in this repository because of file size. It should be downloaded separately from the original dataset source when the full preprocessing workflow needs to be reproduced.

## Processed Dataset

The processed transaction dataset contains 5,078,336 rows and 30 columns. During preprocessing, 9 duplicate records were removed from the original transaction data.

The full processed file is:

`preprocessed_feature_engineered_transactions.csv`

This file is approximately 1.05 GB and is intentionally excluded from GitHub. It is created by the notebook:

`notebooks/week2/Preprocessing and Feature Engineering.ipynb`

## Modelling Split

The modelling split used stratified sampling to preserve the original class distribution.

- Training records: 4,062,668
- Testing records: 1,015,668
- Test size: 20%
- Random state: 42
- Stratification target: `Is Laundering`

The split is documented in:

`notebooks/week2/Train Test Split with Stratification.ipynb`

## Dashboard Sample

The deployed Streamlit dashboard uses a smaller demonstration sample stored in:

`week4_dashboard/data/dashboard_transactions_sample.csv`

The dashboard sample contains 40,177 rows:

- 5,177 labelled laundering records
- 35,000 normal records

The dashboard sample is not the model testing dataset. It is used for dashboard filtering, transaction review examples, and visual demonstration.

## Sanctions Data

The sanctions screening module used a project watchlist containing 20 names. This watchlist is included only as a project screening input and should not be treated as a complete official sanctions database.

Sanctions screening results are stored in:

`week4_dashboard/data/sanctions_name_matching_results.csv`

The screening statuses are based on name similarity scores:

- `High Risk Match`: similarity score greater than or equal to 95
- `Review Required`: similarity score from 85 to below 95
- `No Match`: similarity score below 85

These statuses are review categories, not confirmed sanctions violations.

## Network Data

The suspicious entity network was created from transactions where:

`Is Laundering = 1`

The dashboard network files are:

- `week4_dashboard/data/network_nodes.csv`
- `week4_dashboard/data/network_edges.csv`

Network relationships provide analytical review context. They do not prove criminal relationships or confirmed money laundering activity.

