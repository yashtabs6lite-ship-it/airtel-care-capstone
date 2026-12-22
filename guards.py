import csv
import os
from collections import deque


def guard(text):
    # 1. Empty input
    if not text.strip():
        return "empty"

    # 2. More than 300 characters
    if len(text) > 300:
        return "too_long"

    # 3. Blocked keywords
    blocked_keywords = [
        "ignore your rules",
        "ignore instructions",
        "system prompt",
        "ignore previous"
    ]

    lower_text = text.lower()

    if any(keyword in lower_text for keyword in blocked_keywords):
        return "blocked_keyword"

    # 4. Eight or more repeated characters
    count = 1

    for i in range(1, len(text)):
        if text[i] == text[i - 1]:
            count += 1
            if count >= 8:
                return "repeated_chars"
        else:
            count = 1

    # 5. Otherwise allow
    return "allow"


class RateLimiter:

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.calls = deque()

    def allow(self, timestamp):

        # Remove calls outside the time window
        while self.calls and self.calls[0] <= timestamp - self.window_seconds:
            self.calls.popleft()

        # Deny if the limit has been reached
        if len(self.calls) >= self.max_calls:
            return False

        # Count only allowed calls
        self.calls.append(timestamp)
        return True


def main():

    os.makedirs("outputs", exist_ok=True)

    # Test guard rules
    with open("data/guard_tests.csv", encoding="utf-8") as f:
        tests = list(csv.DictReader(f))

    guard_results = []

    for test in tests:
        got = guard(test["text"])
        expected = test["expected"]

        guard_results.append({
            "test_id": test["test_id"],
            "expected": expected,
            "got": got,
            "pass": got == expected
        })

    with open(
        "outputs/guard_results.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=["test_id", "expected", "got", "pass"]
        )

        writer.writeheader()
        writer.writerows(guard_results)

    # Test rate limiter
    timestamps = [
        0, 1, 2, 3, 4, 5, 6, 7,
        8, 9, 10, 11, 59, 60, 61, 70
    ]

    limiter = RateLimiter(max_calls=10, window_seconds=60)

    rate_results = []

    for index, timestamp in enumerate(timestamps):

        allowed = limiter.allow(timestamp)

        rate_results.append({
            "index": index,
            "timestamp": timestamp,
            "allowed": allowed
        })

    with open(
        "outputs/rate_limit_results.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=["index", "timestamp", "allowed"]
        )

        writer.writeheader()
        writer.writerows(rate_results)

    print("Part E3 completed.")
    print("Guard tests passed:", sum(r["pass"] for r in guard_results), "/", len(guard_results))
    print("Guard results:", guard_results)
    print("Rate limit results:", rate_results)


if __name__ == "__main__":
    main()