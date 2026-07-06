"""
Sanctions Name Matching Module
Deloitte Risk Advisory: AML & Sanctions Compliance Risk Intelligence Platform
Week 2 Deliverable

This script screens account entity names against a sanctions watchlist and
exports a sanctions name matching results file. The logic is intentionally simple
and transparent for a university consulting project.
"""

import re
from difflib import SequenceMatcher

import pandas as pd


ACCOUNTS_PATH = "data/raw/HI-Small_accounts.csv"
WATCHLIST_PATH = "week4_dashboard/data/sanctions_watchlist.csv"
OUTPUT_PATH = "week4_dashboard/data/sanctions_name_matching_results.csv"


def normalize_name(name):
    """Convert names into a consistent format before matching."""
    name = str(name).lower()
    name = re.sub(r"[^a-z0-9\s]", " ", name)
    name = re.sub(r"\s+", " ", name)
    return name.strip()


def calculate_similarity(name_one, name_two):
    """Return a simple similarity score from 0 to 100."""
    score = SequenceMatcher(None, name_one, name_two).ratio()
    return round(score * 100, 2)


def classify_match(score):
    """Assign a review status based on the similarity score."""
    if score >= 95:
        return "High Risk Match"
    if score >= 85:
        return "Review Required"
    return "No Match"


def find_best_match(entity_name, watchlist_names):
    """Find the closest sanctions watchlist name for one entity."""
    best_name = ""
    best_score = 0

    for watchlist_name in watchlist_names:
        score = calculate_similarity(entity_name, watchlist_name)
        if score > best_score:
            best_name = watchlist_name
            best_score = score

    return best_name, best_score


def main():
    accounts = pd.read_csv(ACCOUNTS_PATH)
    sanctions_watchlist = pd.read_csv(WATCHLIST_PATH)

    accounts["Normalized Entity Name"] = accounts["Entity Name"].apply(normalize_name)
    sanctions_watchlist["Normalized Sanctioned Entity Name"] = sanctions_watchlist[
        "Sanctioned Entity Name"
    ].apply(normalize_name)

    unique_entities = accounts[["Entity Name", "Normalized Entity Name"]].drop_duplicates()

    watchlist_lookup = dict(
        zip(
            sanctions_watchlist["Normalized Sanctioned Entity Name"],
            sanctions_watchlist["Sanctioned Entity Name"],
        )
    )
    watchlist_names = sanctions_watchlist["Normalized Sanctioned Entity Name"].tolist()

    results = []

    for _, row in unique_entities.iterrows():
        best_name, similarity_score = find_best_match(
            row["Normalized Entity Name"],
            watchlist_names,
        )

        results.append(
            {
                "Entity Name": row["Entity Name"],
                "Matched Sanctioned Entity": watchlist_lookup[best_name],
                "Similarity Score": similarity_score,
                "Status": classify_match(similarity_score),
            }
        )

    match_results = pd.DataFrame(results)
    match_results.to_csv(OUTPUT_PATH, index=False)

    print("Sanctions name matching completed.")
    print("Results saved to:", OUTPUT_PATH)
    print(match_results["Status"].value_counts())


if __name__ == "__main__":
    main()
