import json

# One contract used for both prompt creation and validation
CONTRACT = {
    "reasoning": "string (one sentence)",
    "customer_name": "string or null",
    "product": "string or null",
    "issue_type": ["billing", "technical", "cancellation", "other"],
    "urgency": ["urgent", "normal", "low"],
    "refund_requested": "boolean",
    "amount_inr": "number or null"
}


def clean_for_prompt(text):
    return " ".join(text.replace("!", "").split())


def build_prompt(text, feedback=""):
    prompt = (
        "Write only valid JSON following this contract:\n"
        + json.dumps(CONTRACT, indent=2)
        + "\n"
    )

    if feedback:
        prompt += feedback + "\n"

    prompt += "MESSAGE: " + text

    return prompt


def parse(raw):
    try:
        result = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("Invalid JSON") from exc

    if not isinstance(result, dict):
        raise ValueError("Response must be a JSON object")

    return result


def check(result):
    problems = []

    for key, rule in CONTRACT.items():

        if key not in result:
            problems.append(f"Missing key: {key}")
            continue

        value = result[key]

        if isinstance(rule, list):
            if value not in rule:
                problems.append(f"Invalid value for {key}")

        elif rule == "string (one sentence)":
            if not isinstance(value, str):
                problems.append(f"{key} must be a string")

        elif rule == "string or null":
            if value is not None and not isinstance(value, str):
                problems.append(f"{key} must be a string or null")

        elif rule == "boolean":
            if not isinstance(value, bool):
                problems.append(f"{key} must be a boolean")

        elif rule == "number or null":
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float))
            ):
                problems.append(f"{key} must be a number or null")

    return problems