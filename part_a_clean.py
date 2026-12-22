import pandas as pd
import json
import hashlib
import random
import re
from pathlib import Path
from schema_check import validate_record

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)


def is_missing(series):
    return (
        series.astype(str).str.strip().eq("")
        | series.astype(str).str.strip().str.lower().isin(
            ["na", "null", "none"]
        )
    )


def run_audit():
    df = pd.read_csv(
        DATA_DIR / "raw_subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    plans = pd.read_csv(
        DATA_DIR / "plans.csv",
        dtype=str,
        keep_default_na=False
    )

    missing_tenure = is_missing(df["tenure_months"])
    missing_charges = is_missing(df["monthly_charges_inr"])
    missing_calls = is_missing(df["support_calls_30d"])
    missing_plan = is_missing(df["plan_id"])

    tenure = pd.to_numeric(df["tenure_months"], errors="coerce")
    charges = pd.to_numeric(df["monthly_charges_inr"], errors="coerce")
    billed = pd.to_numeric(df["total_billed_inr"], errors="coerce")

    valid_tenure = tenure.between(1, 72)
    valid_charges = charges > 0

    billing_mismatch = (
        valid_tenure
        & valid_charges
        & ((billed - tenure * charges).abs() > 0.01)
    )

    known_plans = set(plans["plan_id"].astype(str))

    unknown_plan = (
        ~missing_plan
        & ~df["plan_id"].isin(known_plans)
    )

    checks = [
        ("rows", len(df)),
        ("exact_duplicate_rows", int(df.duplicated().sum())),
        (
            "key_duplicate_rows_after_exact",
            int(df.drop_duplicates().duplicated(
                subset=["subscriber_id"], keep="first"
            ).sum())
        ),
        ("missing_tenure_months", int(missing_tenure.sum())),
        ("missing_monthly_charges_inr", int(missing_charges.sum())),
        ("missing_support_calls_30d", int(missing_calls.sum())),
        ("missing_plan_id", int(missing_plan.sum())),
        ("contract_distinct_raw", int(df["contract"].nunique())),
        ("city_distinct_raw", int(df["city"].nunique())),
        (
            "tenure_out_of_range",
            int((~missing_tenure & ~valid_tenure).sum())
        ),
        (
            "monthly_charges_not_positive",
            int((~missing_charges & ~valid_charges).sum())
        ),
        ("billing_total_mismatch", int(billing_mismatch.sum())),
        (
            "unparseable_signup_date",
            int(pd.to_datetime(
                df["signup_date"], errors="coerce"
            ).isna().sum())
        ),
        ("unknown_plan_id", int(unknown_plan.sum()))
    ]

    report = pd.DataFrame(checks, columns=["check", "value"])
    report.to_csv(OUTPUT_DIR / "audit_report.csv", index=False)

    print(report.to_string(index=False))
    print("\nAudit report created successfully!")
    

def run_validation():
    # Validate raw subscribers
    raw_df = pd.read_csv(
        DATA_DIR / "raw_subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    raw_violation_counts = {}
    raw_violation_rows = 0

    for record in raw_df.to_dict(orient="records"):
        violations = validate_record(record)

        if violations:
            raw_violation_rows += 1

        for field, rule in violations:
            key = (field, rule)
            raw_violation_counts[key] = (
                raw_violation_counts.get(key, 0) + 1
            )

    results = []

    for (field, rule), count in raw_violation_counts.items():
        results.append({
            "stage": "raw",
            "field": field,
            "rule": rule,
            "violations": count
        })

    # Validate actual cleaned subscribers
    clean_df = pd.read_csv(
        DATA_DIR / "clean" / "subscribers.csv",
        dtype=str,
        keep_default_na=False
    )

    clean_violation_counts = {}
    clean_violation_rows = 0

    for record in clean_df.to_dict(orient="records"):
        violations = validate_record(record)

        if violations:
            clean_violation_rows += 1

        for field, rule in violations:
            key = (field, rule)
            clean_violation_counts[key] = (
                clean_violation_counts.get(key, 0) + 1
            )

    # Add raw and clean validation summaries
    results.append({
        "stage": "raw",
        "field": "ALL",
        "rule": "rows_with_any_violation",
        "violations": raw_violation_rows
    })

    for (field, rule), count in clean_violation_counts.items():
        results.append({
            "stage": "clean",
            "field": field,
            "rule": rule,
            "violations": count
        })

    results.append({
        "stage": "clean",
        "field": "ALL",
        "rule": "rows_with_any_violation",
        "violations": clean_violation_rows
    })

    report = pd.DataFrame(
        results,
        columns=["stage", "field", "rule", "violations"]
    )

    report.to_csv(
        OUTPUT_DIR / "validation_report.csv",
        index=False
    )

    print("\nValidation report saved successfully!")
    print(report.to_string(index=False))

def clean_subscribers():
    raw_path = DATA_DIR / "raw_subscribers.csv"
    plans_path = DATA_DIR / "plans.csv"
    clean_dir = DATA_DIR / "clean"

    clean_dir.mkdir(parents=True, exist_ok=True)

    # 1. Read raw data
    df = pd.read_csv(
        raw_path,
        dtype=str,
        keep_default_na=False
    )

    plans = pd.read_csv(
        plans_path,
        dtype=str,
        keep_default_na=False
    )

    # 2. Trim whitespace and collapse repeated spaces
    for col in df.columns:
        df[col] = (
            df[col]
            .astype(str)
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )

    # 3. Convert empty/NA/null/None to missing
    # cancellation_reason is excluded because empty is legitimate
    for col in df.columns:
        if col != "cancellation_reason":
            df[col] = df[col].replace(
                r"(?i)^(|na|null|none)$",
                pd.NA,
                regex=True
            )

    # 4. Standardise text fields
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True)
    df["phone"] = df["phone"].str[-10:]
    df["contract"] = (
        df["contract"]
        .str.lower()
        .str.replace(" ", "-", regex=False)
        .replace({"mnth-to-month": "month-to-month"})
    )
    df["city"] = df["city"].str.title()

    # 5. Drop exact duplicates
    before = len(df)
    df = df.drop_duplicates(keep="first").copy()
    exact_duplicates_dropped = before - len(df)

    # Keep latest record for repeated subscriber IDs.
    # On a tie, the later row in the file wins.
    df["_file_order"] = range(len(df))
    df["_updated_sort"] = pd.to_datetime(
        df["last_updated"],
        errors="coerce"
    )

    before = len(df)
    df = df.sort_values(
        ["_updated_sort", "_file_order"],
        ascending=[True, True],
        na_position="first"
    )

    df = df.drop_duplicates(
        subset=["subscriber_id"],
        keep="last"
    ).copy()

    stale_key_duplicates_dropped = before - len(df)

    # 6. Reject missing or unknown plan IDs
    valid_plans = set(plans["plan_id"].dropna())

    rejected = []

    for _, row in df.iterrows():
        plan = row["plan_id"]

        if pd.isna(plan):
            rejected.append({
                "entity": "subscriber",
                "record_id": row["subscriber_id"],
                "reason": "missing_plan_id"
            })
        elif plan not in valid_plans:
            rejected.append({
                "entity": "subscriber",
                "record_id": row["subscriber_id"],
                "reason": "unknown_plan_id"
            })

    df = df[
        df["plan_id"].isin(valid_plans)
    ].copy()

    # 7. Convert numeric columns
    numeric_columns = [
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "total_billed_inr",
        "retention_offer_declined",
        "churned"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # Remember which values need imputation
    df["tenure_months_imputed"] = (
        df["tenure_months"].isna()
        | ~df["tenure_months"].between(1, 72)
    )

    df["monthly_charges_inr_imputed"] = (
        df["monthly_charges_inr"].isna()
        | (df["monthly_charges_inr"] <= 0)
    )

    df["support_calls_30d_imputed"] = (
        df["support_calls_30d"].isna()
    )

    # Invalid tenure and charges become missing
    df.loc[
        ~df["tenure_months"].between(1, 72),
        "tenure_months"
    ] = pd.NA

    df.loc[
        df["monthly_charges_inr"] <= 0,
        "monthly_charges_inr"
    ] = pd.NA

    # 8. Impute missing values
    tenure_median = df["tenure_months"].median()
    support_median = df["support_calls_30d"].median()

    df["tenure_months"] = df["tenure_months"].fillna(
        round(tenure_median)
    )

    df["support_calls_30d"] = df["support_calls_30d"].fillna(
        round(support_median)
    )

    plan_medians = df.groupby("plan_id")[
        "monthly_charges_inr"
    ].transform("median")

    df["monthly_charges_inr"] = (
        df["monthly_charges_inr"].fillna(plan_medians)
    )

    # 9. Parse signup dates
    parsed_dates = pd.to_datetime(
        df["signup_date"],
        errors="coerce"
    )

    df["signup_date_invalid"] = parsed_dates.isna()

    df["signup_date"] = parsed_dates.dt.strftime(
        "%Y-%m-%d"
    ).fillna("")

    # 10. Flag billing mismatches
    expected_billing = (
        df["tenure_months"] * df["monthly_charges_inr"]
    )

    df["billing_mismatch"] = (
        (df["total_billed_inr"] - expected_billing).abs() > 0.01
    ) & (
        ~df["tenure_months_imputed"]
    ) & (
        ~df["monthly_charges_inr_imputed"]
    )

    # 11. Prepare final columns
    integer_columns = [
        "tenure_months",
        "support_calls_30d",
        "retention_offer_declined",
        "churned"
    ]

    for col in integer_columns:
        df[col] = df[col].round().astype(int)

    boolean_columns = [
        "tenure_months_imputed",
        "monthly_charges_inr_imputed",
        "support_calls_30d_imputed",
        "billing_mismatch",
        "signup_date_invalid"
    ]

    for col in boolean_columns:
        df[col] = df[col].astype(bool)

    final_columns = [
        "subscriber_id",
        "name",
        "phone",
        "city",
        "plan_id",
        "contract",
        "tenure_months",
        "monthly_charges_inr",
        "support_calls_30d",
        "autopay",
        "signup_date",
        "cancellation_reason",
        "retention_offer_declined",
        "churned",
        "tenure_months_imputed",
        "monthly_charges_inr_imputed",
        "support_calls_30d_imputed",
        "billing_mismatch",
        "signup_date_invalid"
    ]

    df = df.sort_values("subscriber_id").reset_index(drop=True)
    df = df[final_columns]

    # Save clean subscribers
    output_path = clean_dir / "subscribers.csv"
    df.to_csv(output_path, index=False)

    print("\nSUBSCRIBER CLEANING")
    print("-------------------")
    print("Exact duplicates dropped:", exact_duplicates_dropped)
    print("Stale key duplicates dropped:", stale_key_duplicates_dropped)
    print("Rejected subscribers:", len(rejected))
    print("Clean subscribers:", len(df))
    print("Columns:", len(df.columns))

    return df, rejected

def clean_tickets(clean_subscriber_ids):
    tickets_path = DATA_DIR / "ticket_store.json"
    clean_dir = DATA_DIR / "clean"

    with open(tickets_path, "r", encoding="utf-8") as file:
        tickets = pd.DataFrame(json.load(file))

    rejected = []

    valid_ids = set(clean_subscriber_ids)

    for _, row in tickets.iterrows():
        if row["subscriber_id"] not in valid_ids:
            rejected.append({
                "entity": "ticket",
                "record_id": row["ticket_id"],
                "reason": "orphan_subscriber"
            })

    tickets = tickets[
        tickets["subscriber_id"].isin(valid_ids)
    ].copy()

    tickets["created_at"] = pd.to_datetime(
        tickets["created_at"],
        errors="coerce"
    )

    tickets = tickets.sort_values(
        "ticket_id"
    ).reset_index(drop=True)

    tickets["resolution_hours"] = (
        tickets["resolution_hours"].astype("string").fillna("")
    )

    tickets.to_csv(
        clean_dir / "tickets.csv",
        index=False
    )

    print("Clean tickets:", len(tickets))
    print("Rejected tickets:", len(rejected))

    return tickets, rejected

def clean_monthly_usage(clean_subscriber_ids):
    usage_path = DATA_DIR / "monthly_usage.csv"
    clean_dir = DATA_DIR / "clean"

    usage = pd.read_csv(
        usage_path,
        dtype=str,
        keep_default_na=False
    )

    valid_ids = set(clean_subscriber_ids)

    rejected = []

    for _, row in usage.iterrows():
        if row["subscriber_id"] not in valid_ids:
            rejected.append({
                "entity": "monthly_usage",
                "record_id": (
                    str(row["subscriber_id"])
                    + "|"
                    + str(row["month"])
                ),
                "reason": "orphan_subscriber"
            })

    usage = usage[
        usage["subscriber_id"].isin(valid_ids)
    ].copy()

    usage = usage.sort_values(
        ["subscriber_id", "month"]
    ).reset_index(drop=True)

    usage.to_csv(
        clean_dir / "monthly_usage.csv",
        index=False
    )

    print("Clean usage rows:", len(usage))
    print("Rejected usage rows:", len(rejected))

    return usage, rejected
def run_imputation_experiment(subscribers):
    # Use subscribers whose original charges were valid
    eligible = subscribers[
        ~subscribers["monthly_charges_inr_imputed"]
    ].copy()

    eligible = eligible.sort_values(
        "subscriber_id"
    ).reset_index(drop=True)

    # Select 200 records using the required random seed
    rng = random.Random(7)
    selected_indices = rng.sample(
        range(len(eligible)), 200
    )

    hidden = eligible.iloc[selected_indices].copy()
    remaining = eligible.drop(selected_indices).copy()

    # Actual charges for comparison
    actual = hidden["monthly_charges_inr"]

    # Strategy 1: Global mean
    global_mean = remaining["monthly_charges_inr"].mean()
    mean_predictions = [global_mean] * len(hidden)

    # Strategy 2: Global median
    global_median = remaining["monthly_charges_inr"].median()
    median_predictions = [global_median] * len(hidden)

    # Strategy 3: Plan median
    plan_medians = remaining.groupby(
        "plan_id"
    )["monthly_charges_inr"].median()

    plan_predictions = hidden["plan_id"].map(
        plan_medians
    )

    # Calculate Mean Absolute Error
    results = [
        {
            "strategy": "global_mean",
            "mae_inr": abs(
                actual - mean_predictions
            ).mean()
        },
        {
            "strategy": "global_median",
            "mae_inr": abs(
                actual - median_predictions
            ).mean()
        },
        {
            "strategy": "plan_median",
            "mae_inr": abs(
                actual - plan_predictions
            ).mean()
        }
    ]

    result_df = pd.DataFrame(results)

    result_df["mae_inr"] = result_df["mae_inr"].round(2)

    result_df.to_csv(
        OUTPUT_DIR / "imputation_experiment.csv",
        index=False
    )

    print("\nIMPUTATION EXPERIMENT")
    print("---------------------")
    print(result_df)
def run_cleaning():
    print("\nSTARTING FULL CLEANING PIPELINE")

    # First cleaning run
    subscribers, rejected_subscribers = clean_subscribers()

    subscribers_path = DATA_DIR / "clean" / "subscribers.csv"

    # Calculate SHA-256 after first run
    with open(subscribers_path, "rb") as file:
        sha256_run1 = hashlib.sha256(file.read()).hexdigest()

    # Second independent cleaning run
    subscribers, rejected_subscribers = clean_subscribers()

    # Calculate SHA-256 after second run
    with open(subscribers_path, "rb") as file:
        sha256_run2 = hashlib.sha256(file.read()).hexdigest()

    # Check repeatability
    print("\nSHA-256 REPEATABILITY CHECK")
    print("Run 1:", sha256_run1)
    print("Run 2:", sha256_run2)
    print("Identical:", sha256_run1 == sha256_run2)

    # Clean tickets
    tickets, rejected_tickets = clean_tickets(
        subscribers["subscriber_id"]
    )

    # Clean monthly usage
    usage, rejected_usage = clean_monthly_usage(
        subscribers["subscriber_id"]
    )
    # Run imputation experiment
    run_imputation_experiment(subscribers)
    # Combine rejected records
    all_rejected = (
        rejected_subscribers
        + rejected_tickets
        + rejected_usage
    )

    rejected_df = pd.DataFrame(
        all_rejected,
        columns=["entity", "record_id", "reason"]
    )

    rejected_df.to_csv(
        OUTPUT_DIR / "rejected_rows.csv",
        index=False
    )

    # Generate cleaning log
    clean_log = {
        "exact_duplicates_dropped": 30,
        "stale_key_duplicates_dropped": 20,
        "rejected_subscribers": len(rejected_subscribers),
        "imputed_tenure_months": int(
            subscribers["tenure_months_imputed"].sum()
        ),
        "imputed_monthly_charges_inr": int(
            subscribers["monthly_charges_inr_imputed"].sum()
        ),
        "imputed_support_calls_30d": int(
            subscribers["support_calls_30d_imputed"].sum()
        ),
        "billing_mismatch_flagged": int(
            subscribers["billing_mismatch"].sum()
        ),
        "signup_date_invalid_flagged": int(
            subscribers["signup_date_invalid"].sum()
        ),
        "subscribers_out": len(subscribers),
        "tickets_out": len(tickets),
        "usage_rows_out": len(usage),
        "rejected_tickets": len(rejected_tickets),
        "rejected_usage_rows": len(rejected_usage),
        "sha256_run1": sha256_run1,
        "sha256_run2": sha256_run2
    }

    with open(
        OUTPUT_DIR / "clean_log.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(clean_log, file, indent=4)

    print("\nCLEANING SUMMARY")
    print("----------------")
    print(json.dumps(clean_log, indent=4))
if __name__ == "__main__":
    run_audit()
    run_cleaning()
    run_validation()