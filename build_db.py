import sqlite3
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
DB_PATH = ROOT / "data" / "care.db"
SCHEMA_PATH = ROOT / "schema.sql"
CLEAN_DIR = ROOT / "data" / "clean"
OUTPUT_DIR = ROOT / "outputs"


def connect_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def load_table(conn, table_name, filename):
    if table_name in ["subscribers", "tickets", "monthly_usage"]:
        file_path = CLEAN_DIR / filename
    else:
        file_path = ROOT / "data" / filename

    df = pd.read_csv(file_path, dtype=str)

    if table_name == "subscribers":
        df["autopay"] = df["autopay"].map({"Yes": 1, "No": 0})

        columns = [
            "subscriber_id", "name", "phone", "city", "plan_id",
            "contract", "tenure_months", "monthly_charges_inr",
            "support_calls_30d", "autopay", "signup_date",
            "cancellation_reason", "retention_offer_declined",
            "churned"
        ]
        df = df[columns]

    elif table_name == "tickets":
        columns = [
            "ticket_id", "subscriber_id", "created_at", "category",
            "channel", "priority", "city", "agent_id",
            "resolution_hours", "text"
        ]
        df = df[columns]

    elif table_name == "monthly_usage":
        df = df[["subscriber_id", "month", "data_gb"]]

    df = df.astype(object).where(pd.notna(df), None)

    df.to_sql(table_name, conn, if_exists="append", index=False)
def test_constraint(conn, test_name, sql, values):
    try:
        conn.execute(sql, values)
        conn.rollback()
        return {
            "test": test_name,
            "raised": False,
            "message": "Insert unexpectedly succeeded"
        }

    except sqlite3.IntegrityError as error:
        conn.rollback()
        return {
            "test": test_name,
            "raised": True,
            "message": str(error)
        }


def run_constraint_tests(conn):
    results = []

    tests = [
        (
            "fk_unknown_plan",
            """
            INSERT INTO subscribers
            (subscriber_id, name, phone, city, plan_id, contract,
             tenure_months, monthly_charges_inr, support_calls_30d,
             autopay, retention_offer_declined, churned)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("TEST_FK", "Test User", "9000000001", "Delhi", "P99",
             "one-year", 12, 500, 0, 1, 0, 0)
        ),
        (
            "pk_duplicate",
            """
            INSERT INTO subscribers
            (subscriber_id, name, phone, city, plan_id, contract,
             tenure_months, monthly_charges_inr, support_calls_30d,
             autopay, retention_offer_declined, churned)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("S0001", "Duplicate", "9000000002", "Delhi", "P01",
             "one-year", 12, 500, 0, 1, 0, 0)
        ),
        (
            "unique_phone",
            """
            INSERT INTO subscribers
            (subscriber_id, name, phone, city, plan_id, contract,
             tenure_months, monthly_charges_inr, support_calls_30d,
             autopay, retention_offer_declined, churned)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("TEST_PHONE", "Phone Test",
             conn.execute(
                 "SELECT phone FROM subscribers LIMIT 1"
             ).fetchone()[0],
             "Delhi", "P01", "one-year", 12, 500, 0, 1, 0, 0)
        ),
        (
            "not_null_name",
            """
            INSERT INTO subscribers
            (subscriber_id, name, phone, city, plan_id, contract,
             tenure_months, monthly_charges_inr, support_calls_30d,
             autopay, retention_offer_declined, churned)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("TEST_NULL", None, "9000000003", "Delhi", "P01",
             "one-year", 12, 500, 0, 1, 0, 0)
        ),
        (
            "fk_unknown_subscriber",
            """
            INSERT INTO tickets
            (ticket_id, subscriber_id, created_at, category, channel,
             priority, city, agent_id, resolution_hours, text)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("TEST_TICKET", "S9999", "2026-01-01",
             "Billing", "Phone", "High", "Delhi",
             conn.execute(
                 "SELECT agent_id FROM agents LIMIT 1"
             ).fetchone()[0],
             2, "Test ticket")
        )
    ]

    for test_name, sql, values in tests:
        results.append(test_constraint(conn, test_name, sql, values))

    try:
        conn.execute(
            """
            INSERT INTO subscribers
            (subscriber_id, name, phone, city, plan_id, contract,
             tenure_months, monthly_charges_inr, autopay,
             retention_offer_declined, churned)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("TEST_DEFAULT", "Default Test", "9000000004",
             "Delhi", "P01", "one-year", 12, 500, 1, 0, 0)
        )

        row = conn.execute(
            """
            SELECT country, support_calls_30d
            FROM subscribers
            WHERE subscriber_id = ?
            """,
            ("TEST_DEFAULT",)
        ).fetchone()

        results.append({
            "test": "defaults",
            "raised": False,
            "message": f"country={row[0]};support_calls_30d={row[1]}"
        })

    finally:
        conn.rollback()

    pd.DataFrame(results).to_csv(
        OUTPUT_DIR / "constraint_tests.csv", index=False
    )


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    DB_PATH.parent.mkdir(exist_ok=True)

    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = connect_db()

    try:
        schema = SCHEMA_PATH.read_text(encoding="utf-8")
        conn.executescript(schema)

        load_table(conn, "plans", "plans.csv")
        load_table(conn, "subscribers", "subscribers.csv")
        load_table(conn, "agents", "agents.csv")
        load_table(conn, "tickets", "tickets.csv")
        load_table(conn, "monthly_usage", "monthly_usage.csv")

        conn.commit()

        counts = []
        for table in [
            "plans", "subscribers", "agents", "tickets", "monthly_usage"
        ]:
            count = conn.execute(
                f"SELECT COUNT(*) FROM {table}"
            ).fetchone()[0]

            counts.append({"table": table, "rows": count})

        pd.DataFrame(counts).to_csv(
            OUTPUT_DIR / "db_counts.csv", index=False
        )

        run_constraint_tests(conn)

        print("Database created successfully!")
        print(pd.DataFrame(counts).to_string(index=False))
        print("\nConstraint tests saved.")

    finally:
        conn.close()


if __name__ == "__main__":
    main()