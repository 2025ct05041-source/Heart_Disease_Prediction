#!/usr/bin/env python3
"""
Verify the deployed prediction API end to end.

Checks
  1. GET /health returns 200 and reports the model as loaded
  2. POST /predict with the sample patient returns 200 with all fields
  3. The prediction is 0 or 1 and confidence lies between 0.5 and 1.0
  4. Repeating the request returns an identical result
  5. An invalid category (cp = 9) is rejected with 422
  6. GET /docs returns 200

Uses only the Python standard library, so it runs anywhere.

Usage
  python scripts/verify_endpoints.py --base-url http://localhost
  python scripts/verify_endpoints.py --base-url http://localhost --log logs/verify.log

Exit code 0 means every check passed.
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from urllib import error, request

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_FILE = ROOT / "sample_request.json"
RESPONSE_FIELDS = {"prediction", "label", "confidence", "probability_disease",
                   "threshold", "model_version"}


def call(base_url: str, method: str, path: str, payload=None):
    """Return (status, body bytes). HTTP errors are returned, not raised."""
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = request.Request(base_url.rstrip("/") + path, data=data,
                          method=method, headers=headers)
    try:
        with request.urlopen(req, timeout=10) as resp:
            return resp.status, resp.read()
    except error.HTTPError as exc:
        return exc.code, exc.read()


def run_checks(base_url: str, sample: dict) -> list[tuple[str, bool, str]]:
    results: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        results.append((name, ok, detail))
        status = "PASS" if ok else "FAIL"
        suffix = f": {detail}" if detail else ""
        print(f"[{status}] {name}{suffix}")

    # 1. Health
    status, body = call(base_url, "GET", "/health")
    health = json.loads(body) if status == 200 else {}
    check("GET /health returns 200", status == 200, f"status={status}")
    check("model is loaded", health.get("model_loaded") is True,
          f"model_version={health.get('model_version', 'n/a')}")

    # 2-4. Prediction
    status, body = call(base_url, "POST", "/predict", sample)
    check("POST /predict returns 200", status == 200, f"status={status}")
    if status == 200:
        result = json.loads(body)
        check("response contains all fields", RESPONSE_FIELDS.issubset(result),
              f"missing={sorted(RESPONSE_FIELDS - set(result))}" if
              not RESPONSE_FIELDS.issubset(result) else "")
        check("prediction is 0 or 1", result.get("prediction") in (0, 1),
              f"prediction={result.get('prediction')}")
        confidence = result.get("confidence", -1)
        check("confidence is between 0.5 and 1.0", 0.5 <= confidence <= 1.0,
              f"confidence={confidence}, label={result.get('label')}")

        status2, body2 = call(base_url, "POST", "/predict", sample)
        check("repeated request gives identical result",
              status2 == 200 and json.loads(body2) == result)

    # 5. Validation
    status, _ = call(base_url, "POST", "/predict", {**sample, "cp": 9})
    check("invalid input is rejected with 422", status == 422, f"status={status}")

    # 6. Interactive docs
    status, _ = call(base_url, "GET", "/docs")
    check("GET /docs returns 200", status == 200, f"status={status}")

    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://localhost",
                        help="Base URL of the API (default: http://localhost)")
    parser.add_argument("--log", type=Path, help="Also write the results to this file")
    args = parser.parse_args()

    sample = json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))
    print(f"Verifying {args.base_url} at {datetime.now().isoformat(timespec='seconds')}")

    try:
        results = run_checks(args.base_url, sample)
    except error.URLError as exc:
        print(f"[FAIL] Cannot reach {args.base_url}: {exc.reason}")
        print("Check that the pods are running and the Service has an address.")
        return 1

    passed = sum(ok for _, ok, _ in results)
    summary = f"{passed}/{len(results)} checks passed"
    print(f"\n{summary}")

    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        lines = [f"[{'PASS' if ok else 'FAIL'}] {name} {detail}".rstrip()
                 for name, ok, detail in results]
        args.log.write_text("\n".join(lines + ["", summary]) + "\n", encoding="utf-8")
        print(f"Saved {args.log}")

    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
