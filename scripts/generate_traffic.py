#!/usr/bin/env python3
"""
Send synthetic patient requests to the API, to populate the monitoring dashboards.

Most requests are valid. A configurable share are invalid (cp = 9), so the 422 panels
show activity. Each request gets its own X-Request-ID, so it can be traced in the logs.
Uses only the standard library.

Usage
  python scripts/generate_traffic.py --url http://localhost:8000 --requests 200
"""

import argparse
import json
import random
import time
import uuid
from collections import Counter
from urllib import error, request


def random_patient(rng: random.Random) -> dict:
    """A plausible patient drawn from the UCI value ranges."""
    return {
        "age": rng.randint(29, 77),
        "sex": rng.choice([0, 1]),
        "cp": rng.choice([1, 2, 3, 4]),
        "trestbps": rng.randint(94, 200),
        "chol": rng.randint(126, 564),
        "fbs": rng.choice([0, 1]),
        "restecg": rng.choice([0, 1, 2]),
        "thalach": rng.randint(71, 202),
        "exang": rng.choice([0, 1]),
        "oldpeak": round(rng.uniform(0.0, 6.0), 1),
        "slope": rng.choice([1, 2, 3]),
        "ca": rng.choice([0, 1, 2, 3, None]),
        "thal": rng.choice([3, 6, 7, None]),
    }


def send(url: str, payload: dict) -> str:
    """POST one request and return its status as a string. Never raises."""
    body = json.dumps(payload).encode("utf-8")
    req = request.Request(url, data=body, method="POST", headers={
        "Content-Type": "application/json",
        "X-Request-ID": uuid.uuid4().hex,
    })
    try:
        with request.urlopen(req, timeout=10) as resp:
            return str(resp.status)
    except error.HTTPError as exc:
        return str(exc.code)
    except error.URLError:
        return "unreachable"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://localhost:8000",
                        help="API base URL (default: http://localhost:8000)")
    parser.add_argument("--requests", type=int, default=200, help="number of requests")
    parser.add_argument("--delay", type=float, default=0.1,
                        help="seconds between requests (default 0.1)")
    parser.add_argument("--invalid-rate", type=float, default=0.05,
                        help="share of deliberately invalid requests (default 0.05)")
    parser.add_argument("--seed", type=int, default=7, help="random seed for repeatable traffic")
    args = parser.parse_args()

    endpoint = args.url.rstrip("/") + "/predict"
    rng = random.Random(args.seed)
    counts: Counter[str] = Counter()

    for _ in range(args.requests):
        payload = random_patient(rng)
        if rng.random() < args.invalid_rate:
            payload["cp"] = 9  # outside the allowed codes, so the API returns 422
        counts[send(endpoint, payload)] += 1
        time.sleep(args.delay)

    print(f"Sent {args.requests} requests to {endpoint}")
    for status, n in sorted(counts.items()):
        print(f"  status {status}: {n}")


if __name__ == "__main__":
    main()
