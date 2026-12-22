import json
from pathlib import Path

import pandas as pd


OUTPUT = Path("outputs")
OUTPUT.mkdir(exist_ok=True)

# 1. Load the four datasets
extractions = pd.read_csv(OUTPUT / "extraction_results.csv")
tickets = pd.read_csv("data/clean/tickets.csv")
scores = pd.read_csv(OUTPUT / "churn_scores.csv")
features = pd.read_csv(OUTPUT / "subscriber_features.csv")

# 2. Keep only accepted extractions
accepted = extractions[
    extractions["status"].str.lower() == "accepted"
].copy()

# 3. Attach ticket dates and subscriber IDs
merged = accepted.merge(
    tickets[["ticket_id", "subscriber_id", "created_at"]],
    on="ticket_id",
    how="inner",
    validate="one_to_one"
)

# 4. Attach churn probabilities and risk bands
merged = merged.merge(
    scores[["subscriber_id", "churn_probability", "risk_band"]],
    on="subscriber_id",
    how="inner",
    validate="many_to_one"
)

# 5. Define sorting order
urgency_order = {
    "urgent": 0,
    "normal": 1,
    "low": 2
}

risk_order = {
    "High": 0,
    "Medium": 1,
    "Low": 2
}

merged["urgency_order"] = merged["urgency"].map(urgency_order)
merged["risk_order"] = merged["risk_band"].map(risk_order)

# 6. Build urgency-only queue
urgency_queue = merged.sort_values(
    ["urgency_order", "created_at", "ticket_id"]
).head(25).copy()

# 7. Build risk-aware queue
risk_queue = merged.sort_values(
    ["urgency_order", "risk_order", "created_at", "ticket_id"]
).head(25).copy()

# 8. Save risk-aware priority queue
priority_queue = risk_queue[
    [
        "ticket_id",
        "subscriber_id",
        "urgency",
        "issue_type",
        "risk_band",
        "churn_probability"
    ]
]

priority_queue.to_csv(
    OUTPUT / "priority_queue.csv",
    index=False
)

# 9. Calculate churn rates using distinct subscribers
subscriber_churn = features[
    ["subscriber_id", "churned"]
].drop_duplicates("subscriber_id")

base_churn_rate = subscriber_churn["churned"].mean()


def calculate_queue_rate(queue):
    distinct_ids = queue["subscriber_id"].drop_duplicates()

    matched = distinct_ids.to_frame().merge(
        subscriber_churn,
        on="subscriber_id",
        how="left",
        validate="one_to_one"
    )

    return len(matched), matched["churned"].mean()


urgency_count, urgency_rate = calculate_queue_rate(urgency_queue)
risk_count, risk_rate = calculate_queue_rate(risk_queue)

# 10. Build evaluation report
evaluation = {
    "base_churn_rate": round(float(base_churn_rate), 4),
    "urgency_only_distinct_subscribers": int(urgency_count),
    "urgency_only_churn_rate": round(float(urgency_rate), 4),
    "risk_aware_distinct_subscribers": int(risk_count),
    "risk_aware_churn_rate": round(float(risk_rate), 4),
    "risk_aware_lift": round(float(risk_rate / base_churn_rate), 2),
    "urgency_only_low_band_tickets": int(
        (urgency_queue["risk_band"] == "Low").sum()
    )
}

with open(
    OUTPUT / "queue_evaluation.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(evaluation, f, indent=4)

# 11. Print results
print("Accepted extractions:", len(accepted))
print("\nPriority queue saved successfully.")
print(priority_queue.head())

print("\nQueue evaluation:")
print(json.dumps(evaluation, indent=4))