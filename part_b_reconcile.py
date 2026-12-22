from pathlib import Path
import sqlite3
import time

import pandas as pd
import numpy as np
import duckdb


# SQL ROUND uses half-away-from-zero, while pandas uses
# half-to-even. A tolerance of 0.01 + 1e-9 handles
# the resulting one-paisa rounding difference in q08.

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CLEAN_DIR = DATA_DIR / "clean"
OUTPUT_DIR = ROOT / "outputs"
DB_PATH = DATA_DIR / "care.db"

OUTPUT_DIR.mkdir(exist_ok=True)


def load_clean_data():
    """Load the cleaned datasets needed for reconciliation."""
    subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv")
    tickets = pd.read_csv(CLEAN_DIR / "tickets.csv")
    usage = pd.read_csv(CLEAN_DIR / "monthly_usage.csv")
    plans = pd.read_csv(DATA_DIR / "plans.csv")
    agents = pd.read_csv(DATA_DIR / "agents.csv")

    return subscribers, tickets, usage, plans, agents


def load_sql_output(query_name):
    """Load an already-generated SQL query result."""
    return pd.read_csv(OUTPUT_DIR / f"sql_{query_name}.csv")

def pandas_q02(subscribers, plans):
    """Reproduce SQL q02 using pandas."""
    merged = subscribers.merge(
        plans[["plan_id", "plan_name"]],
        on="plan_id",
        how="inner"
    )

    result = (
        merged.groupby(["plan_id", "plan_name"], as_index=False)
        .agg(
            subscriber_count=("subscriber_id", "count"),
            avg_monthly_charges_inr=("monthly_charges_inr", "mean"),
            churn_rate=("churned", "mean")
        )
    )

    result["avg_monthly_charges_inr"] = (
        result["avg_monthly_charges_inr"].round(2)
    )
    result["churn_rate"] = (result["churn_rate"] * 100).round(2)

    return result.sort_values("plan_id").reset_index(drop=True)

def pandas_q03(subscribers, plans):
    """Reproduce SQL q03 using pandas LEFT JOIN."""

    result = plans[["plan_id", "plan_name"]].merge(
        subscribers.groupby("plan_id").size().reset_index(
            name="subscriber_count"
        ),
        on="plan_id",
        how="left"
    )

    result["subscriber_count"] = (
        result["subscriber_count"].fillna(0).astype(int)
    )

    return result.sort_values("plan_id").reset_index(drop=True)

def pandas_q05(tickets):
    """Reproduce SQL q05 using Python sets."""

    billing = set(
        tickets.loc[
            tickets["category"].str.lower() == "billing",
            "subscriber_id"
        ]
    )

    router = set(
        tickets.loc[
            tickets["category"].str.lower() == "router",
            "subscriber_id"
        ]
    )

    return pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router)
    }])

def pandas_q07(subscribers):
    """Reproduce SQL q07 using pandas ranking functions."""

    df = subscribers.copy()

    df["city_avg"] = (
        df.groupby("city")["monthly_charges_inr"].transform("mean")
    )

    df["row_num"] = (
        df.groupby("city")["monthly_charges_inr"]
        .rank(method="first", ascending=False)
    )

    df["rank"] = (
        df.groupby("city")["monthly_charges_inr"]
        .rank(method="min", ascending=False)
    )

    df["dense_rank"] = (
        df.groupby("city")["monthly_charges_inr"]
        .rank(method="dense", ascending=False)
    )

    df = df.sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"],
        ascending=[True, False, True]
    )

    df = df[df["row_num"] <= 3]

    return df[
        [
            "subscriber_id",
            "city",
            "monthly_charges_inr",
            "row_num",
            "rank",
            "dense_rank",
            "city_avg"
        ]
    ].reset_index(drop=True)

def pandas_q08(usage):
    """Reproduce SQL q08 using shift and rolling averages."""

    df = usage.copy()

    df["month"] = pd.to_datetime(df["month"])

    df = df.sort_values(
        ["subscriber_id", "month"]
    ).reset_index(drop=True)

    grouped = df.groupby("subscriber_id")["data_gb"]

    df["previous_month_gb"] = grouped.shift(1)

    df["usage_change_pct"] = (
        (df["data_gb"] - df["previous_month_gb"])
        / df["previous_month_gb"]
        * 100
    )

    df["three_month_avg_gb"] = (
        df.groupby("subscriber_id")["data_gb"]
        .transform(lambda s: s.rolling(3, min_periods=1).mean())
    )

    result = df[df["month"].dt.strftime("%Y-%m") == "2026-10"].copy()

    result["usage_change_pct"] = result["usage_change_pct"].round(2)
    result["three_month_avg_gb"] = result["three_month_avg_gb"].round(2)

    return result[
        [
            "subscriber_id",
            "data_gb",
            "previous_month_gb",
            "usage_change_pct",
            "three_month_avg_gb"
        ]
    ].reset_index(drop=True)

def duckdb_q07(subscribers):
    """Reproduce SQL q07 using DuckDB window functions."""

    duckdb.register("subscribers_df", subscribers)

    result = duckdb.sql("""
        SELECT
            subscriber_id,
            city,
            monthly_charges_inr,
            ROW_NUMBER() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC, subscriber_id ASC
            ) AS row_num,
            RANK() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC
            ) AS rank,
            DENSE_RANK() OVER (
                PARTITION BY city
                ORDER BY monthly_charges_inr DESC
            ) AS dense_rank,
            AVG(monthly_charges_inr) OVER (
                PARTITION BY city
            ) AS city_avg
        FROM subscribers_df
        QUALIFY row_num <= 3
        ORDER BY city, monthly_charges_inr DESC, subscriber_id
    """).df()

    return result

def prepare_pandas_results(q02, q03, q07, q08):
    """Align Pandas column names with SQL output columns."""

    q02 = q02.rename(columns={
        "subscriber_count": "subscribers",
        "avg_monthly_charges_inr": "avg_charges_inr",
        "churn_rate": "churn_rate_pct"
    })

    q03 = q03.rename(columns={
        "subscriber_count": "subscribers"
    })

    q07 = q07.rename(columns={
        "rank": "rnk",
        "dense_rank": "dense_rnk",
        "city_avg": "city_avg_charges_inr"
    })

    q07["row_num"] = q07["row_num"].astype(int)
    q07["rnk"] = q07["rnk"].astype(int)
    q07["dense_rnk"] = q07["dense_rnk"].astype(int)

    q08 = q08.rename(columns={
        "data_gb": "usage_oct_gb",
        "previous_month_gb": "usage_sep_gb",
        "three_month_avg_gb": "usage_3m_avg_gb"
    })

    q02 = q02[
        ["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]
    ]

    q07 = q07[
        [
            "city", "subscriber_id", "monthly_charges_inr",
            "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"
        ]
    ]

    return q02, q03, q07, q08

def compare_results(sql_df, other_df):
    """Compare two DataFrames, including numeric tolerance."""

    if list(sql_df.columns) != list(other_df.columns):
        return False

    if len(sql_df) != len(other_df):
        return False

    sql_df = sql_df.reset_index(drop=True)
    other_df = other_df.reset_index(drop=True)

    for column in sql_df.columns:
        if pd.api.types.is_numeric_dtype(sql_df[column]):
            a = pd.to_numeric(sql_df[column], errors="coerce")
            b = pd.to_numeric(other_df[column], errors="coerce")

            if not np.allclose(
                a,
                b,
                atol=0.01 + 1e-9,
                rtol=0,
                equal_nan=True
            ):
                return False
        else:
            if not sql_df[column].fillna("").astype(str).equals(
                other_df[column].fillna("").astype(str)
            ):
                return False

    return True

def run_reconciliation():
    subscribers, tickets, usage, plans, agents = load_clean_data()

    # Load SQL results
    sql_q02 = load_sql_output("q02_plan_summary")
    sql_q03 = load_sql_output("q03_plan_leftjoin")
    sql_q05 = load_sql_output("q05_set_operations")
    sql_q07 = load_sql_output("q07_top_per_city")
    sql_q08 = load_sql_output("q08_usage_trend")

    # Run Pandas calculations
    p02 = pandas_q02(subscribers, plans)
    p03 = pandas_q03(subscribers, plans)
    p05 = pandas_q05(tickets)
    p07 = pandas_q07(subscribers)
    p08 = pandas_q08(usage)

    p02, p03, p07, p08 = prepare_pandas_results(
        p02, p03, p07, p08
    )

      # Run DuckDB q07
    d07 = duckdb_q07(subscribers).rename(columns={
        "rank": "rnk",
        "dense_rank": "dense_rnk",
        "city_avg": "city_avg_charges_inr"
    })

    d07 = d07[
        [
            "city", "subscriber_id", "monthly_charges_inr",
            "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"
        ]
    ]

    print("\nDUCKDB Q07 DIAGNOSTIC")
    print("SQL columns:", list(sql_q07.columns))
    print("DuckDB columns:", list(d07.columns))

    print("\nSQL first 5 rows:")
    print(sql_q07.head().to_string(index=False))

    print("\nDuckDB first 5 rows:")
    print(d07.head().to_string(index=False))

    # Compare results
    comparisons = [
        ("q02", "pandas", sql_q02, p02),
        ("q03", "pandas", sql_q03, p03),
        ("q05", "pandas", sql_q05, p05),
        ("q07", "pandas", sql_q07, p07),
        ("q08", "pandas", sql_q08, p08),
        ("q07", "duckdb", sql_q07, d07),
    ]

    rows = []

    for query, engine, sql_df, other_df in comparisons:
        rows.append({
            "query": query,
            "engine": engine,
            "rows_sql": len(sql_df),
            "rows_other": len(other_df),
            "match": compare_results(sql_df, other_df)
        })

    report = pd.DataFrame(rows)

    report.to_csv(
        OUTPUT_DIR / "sql_pandas_reconciliation.csv",
        index=False
    )

    print("\nRECONCILIATION RESULTS")
    print(report.to_string(index=False))


def check_q01_unpaged():
    """Run q01 without LIMIT and OFFSET and save its row count."""

    conn = sqlite3.connect(DB_PATH)

    query = """
        SELECT COUNT(*)
        FROM subscribers
        WHERE city IN ('Delhi', 'Pune')
          AND monthly_charges_inr BETWEEN 600 AND 900
          AND name LIKE 'A%'
    """

    count = conn.execute(query).fetchone()[0]
    conn.close()

    with open(OUTPUT_DIR / "q01_unpaged_rows.txt", "w") as file:
        file.write(str(count) + "\n")

    print("\nQ01 unpaged rows:", count)
def get_sql_query(query_name):
    """Extract a named SQL query from queries.sql."""

    import re

    sql_text = (ROOT / "queries.sql").read_text(encoding="utf-8")

    pattern = rf"-- name: {query_name}\s*\n(.*?);"
    match = re.search(pattern, sql_text, re.DOTALL)

    if not match:
        raise ValueError(f"Query not found: {query_name}")

    return match.group(1) + ";"
def duckdb_q08(usage):
    """Reproduce q08 using DuckDB window functions."""

    duckdb.register("usage_df", usage)

    result = duckdb.sql("""
        WITH usage_features AS (
            SELECT
                subscriber_id,
                month,
                data_gb,
                LAG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month
                ) AS previous_month_gb,
                AVG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month
                    ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                ) AS three_month_avg_gb
            FROM usage_df
        )
        SELECT
            subscriber_id,
            data_gb AS usage_oct_gb,
            previous_month_gb AS usage_sep_gb,
            ROUND(
                (data_gb - previous_month_gb)
                * 100.0 / previous_month_gb, 2
            ) AS usage_change_pct,
            ROUND(three_month_avg_gb, 2) AS usage_3m_avg_gb
        FROM usage_features
        WHERE month = '2026-10'
        ORDER BY subscriber_id
    """).df()

    return result

def run_engine_comparison():
    subscribers, tickets, usage, plans, agents = load_clean_data()

    conn = sqlite3.connect(DB_PATH)

    results = []

    # SQLite timings
    for query_name in ["q07_top_per_city", "q08_usage_trend"]:
        query = get_sql_query(query_name)

        start = time.perf_counter()
        pd.read_sql_query(query, conn)
        elapsed = time.perf_counter() - start

        results.append({
            "engine": "sqlite",
            "query": query_name,
            "seconds": round(elapsed, 6)
        })

    conn.close()

    # Pandas timings
    pandas_functions = {
        "q07_top_per_city": lambda: pandas_q07(subscribers),
        "q08_usage_trend": lambda: pandas_q08(usage)
    }

    for query_name, function in pandas_functions.items():
        start = time.perf_counter()
        function()
        elapsed = time.perf_counter() - start

        results.append({
            "engine": "pandas",
            "query": query_name,
            "seconds": round(elapsed, 6)
        })

    # DuckDB timings
    duckdb_functions = {
        "q07_top_per_city": lambda: duckdb_q07(subscribers),
        "q08_usage_trend": lambda: duckdb_q08(usage)
    }

    for query_name, function in duckdb_functions.items():
        start = time.perf_counter()
        function()
        elapsed = time.perf_counter() - start

        results.append({
            "engine": "duckdb",
            "query": query_name,
            "seconds": round(elapsed, 6)
        })

    report = pd.DataFrame(results)

    report.to_csv(
        OUTPUT_DIR / "engine_comparison.csv",
        index=False
    )

    print("\nENGINE PERFORMANCE COMPARISON")
    print(report.to_string(index=False))
    
if __name__ == "__main__":
    check_q01_unpaged()
    run_reconciliation()
    run_engine_comparison()
  