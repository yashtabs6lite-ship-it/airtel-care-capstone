import csv
import json
import os

from contract import clean_for_prompt, build_prompt, parse, check
from mock_llm import mock_extract


def extract(ticket_id, text, max_attempts):
    last_failure = ""
    prompt_chars = 0

    for attempt in range(1, max_attempts + 1):
        feedback = ""

        if last_failure:
            feedback = (
                "Your previous response was invalid: " + last_failure
            )

        prompt = build_prompt(text, feedback)
        prompt_chars += len(prompt)

        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            result = parse(raw)
        except ValueError:
            last_failure = "parse"
            continue

        problems = check(result)

        if problems:
            last_failure = "validation: " + "; ".join(problems)
            continue

        return {
            "status": "accepted",
            "attempts": attempt,
            "failure_reason": "",
            "issue_type": result["issue_type"],
            "urgency": result["urgency"],
            "prompt_chars": prompt_chars
        }

    return {
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_failure,
        "issue_type": "",
        "urgency": "",
        "prompt_chars": prompt_chars
    }


def main():
    input_file = "data/clean/tickets.csv"
    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)

    with open(input_file, encoding="utf-8", newline="") as f:
        tickets = list(csv.DictReader(f))

    tickets.sort(key=lambda row: row["ticket_id"])
    tickets = tickets[:300]

    original_texts = [row["text"] for row in tickets]
    cleaned_texts = [clean_for_prompt(text) for text in original_texts]

    chars_before = sum(len(text) for text in original_texts)
    chars_after = sum(len(text) for text in cleaned_texts)

    reduction = (
        (chars_before - chars_after) / chars_before * 100
        if chars_before else 0
    )

    with open(
        os.path.join(output_dir, "prompt_cleaning.json"),
        "w",
        encoding="utf-8"
    ) as f:
        json.dump({
            "chars_before": chars_before,
            "chars_after": chars_after,
            "reduction_pct": round(reduction, 2)
        }, f, indent=2)

    tradeoff = []

    for max_attempts in (1, 2, 3):
        results = [
            extract(row["ticket_id"], text, max_attempts)
            for row, text in zip(tickets, cleaned_texts)
        ]

        accepted = sum(r["status"] == "accepted" for r in results)
        rejected = len(results) - accepted
        total_calls = sum(r["attempts"] for r in results)
        total_prompt_chars = sum(r["prompt_chars"] for r in results)

        tradeoff.append({
            "max_attempts": max_attempts,
            "accepted": accepted,
            "rejected": rejected,
            "mean_attempts": round(total_calls / len(results), 4),
            "prompt_chars": total_prompt_chars
        })

        if max_attempts == 2:
            with open(
                os.path.join(output_dir, "extraction_results.csv"),
                "w",
                newline="",
                encoding="utf-8"
            ) as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "ticket_id",
                        "status",
                        "attempts",
                        "failure_reason",
                        "issue_type",
                        "urgency"
                    ]
                )
                writer.writeheader()

                for row, result in zip(tickets, results):
                    writer.writerow({
                        "ticket_id": row["ticket_id"],
                        "status": result["status"],
                        "attempts": result["attempts"],
                        "failure_reason": result["failure_reason"],
                        "issue_type": result["issue_type"],
                        "urgency": result["urgency"]
                    })

            category_map = {
                "billing": "billing",
                "router": "technical",
                "roaming": "technical",
                "sim": "technical",
                "cancellation": "cancellation",
                "other": "other"
            }

            correct = 0
            accepted_count = 0

            for row, result in zip(tickets, results):
                if result["status"] == "accepted":
                    accepted_count += 1
                    category = row["category"].lower()
                    expected = category_map.get(category, "other")

                    if result["issue_type"] == expected:
                        correct += 1

            agreement = correct / accepted_count if accepted_count else 0

            with open(
                os.path.join(output_dir, "extraction_quality.json"),
                "w",
                encoding="utf-8"
            ) as f:
                json.dump({
                    "accepted": accepted_count,
                    "issue_type_agreement": round(agreement, 4)
                }, f, indent=2)

    with open(
        os.path.join(output_dir, "extraction_tradeoff.csv"),
        "w",
        newline="",
        encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "max_attempts",
                "accepted",
                "rejected",
                "mean_attempts",
                "prompt_chars"
            ]
        )
        writer.writeheader()
        writer.writerows(tradeoff)

    print("Part E1 extraction completed.")
    print(tradeoff)


if __name__ == "__main__":
    main()