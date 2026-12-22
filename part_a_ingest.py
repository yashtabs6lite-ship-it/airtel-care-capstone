import os
import json
import time
from pathlib import Path

import requests

from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):

    token = os.environ.get("CARE_API_TOKEN", "demo-key")

    headers = {
        "Authorization": f"Bearer {token}"
    }

    rows = []
    stats = {
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0
    }

    page = 1

    while True:

        failures = 0

        while True:

            try:
                stats["api_calls"] += 1

                response = api.get(
                    page=page,
                    per_page=per_page,
                    headers=headers
                )

            except requests.exceptions.Timeout:

                stats["timeouts"] += 1
                failures += 1

                if failures >= 5:
                    raise RuntimeError(
                        f"Page {page} failed after 5 attempts"
                    )

                wait = 2 ** (failures - 1)

                stats["simulated_wait_seconds"] += wait
                sleep(wait)

                continue

            status = response.status_code

            if status in (400, 401):
                raise RuntimeError(
                    f"API authentication/request error: {status}"
                )

            if status == 429:

                stats["rate_limited_429"] += 1
                failures += 1

                if failures >= 5:
                    raise RuntimeError(
                        f"Page {page} failed after 5 attempts"
                    )

                retry_after = response.headers.get("Retry-After")

                if retry_after is not None:
                    wait = float(retry_after)
                else:
                    wait = 2 ** (failures - 1)

                stats["simulated_wait_seconds"] += wait
                sleep(wait)

                continue

            if not response.ok:
                raise RuntimeError(
                    f"Unexpected API status: {status}"
                )

            data = response.json()
            break

        if not data:
            break

        rows.extend(data)

        stats["pages_with_data"] += 1

        page += 1

    # Remove duplicate ticket IDs, keeping the first occurrence.

    unique_rows = []
    seen = set()

    for row in rows:

        ticket_id = row["ticket_id"]

        if ticket_id not in seen:
            seen.add(ticket_id)
            unique_rows.append(row)

    stats["raw_rows_fetched"] = len(rows)
    stats["unique_tickets"] = len(unique_rows)
    stats["duplicates_removed"] = len(rows) - len(unique_rows)

    return unique_rows, stats


def main():

    Path("outputs").mkdir(exist_ok=True)

    api = MockTicketAPI()

    rows, stats = fetch_all(
        api,
        per_page=50,
        sleep=lambda seconds: None
    )

    # Test authentication separately.

    auth_failure_status = None
    auth_failure_retried = False

    test_api = MockTicketAPI()

    try:
        response = test_api.get(
            page=1,
            per_page=50,
            headers={}
        )

        if response.status_code in (400, 401):
            raise RuntimeError(
                f"Authentication test failed: {response.status_code}"
            )

    except RuntimeError as error:

        if "401" in str(error):
            auth_failure_status = 401

    report = {
        "raw_rows_fetched": stats["raw_rows_fetched"],
        "unique_tickets": stats["unique_tickets"],
        "duplicates_removed": stats["duplicates_removed"],
        "api_calls": stats["api_calls"],
        "pages_with_data": stats["pages_with_data"],
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": stats["simulated_wait_seconds"],
        "auth_failure_status": auth_failure_status,
        "auth_failure_retried": auth_failure_retried
    }

    with open(
        "outputs/ingest_report.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(report, file, indent=4)

    print("Ticket ingestion completed successfully!")
    print(json.dumps(report, indent=4))


if __name__ == "__main__":
    main()