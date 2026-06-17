"""
Sends synthetic traffic to the running FastAPI service so you have
something to watch move in Grafana.

Phase 1 ("normal"): samples real rows from the model's reference
distribution (via GET /reference) and sends them, with a touch of
jitter for variety. Drift metrics should stay quiet during this phase.

Phase 2 ("drifted"): takes those same reference rows and applies a
systematic shift + extra noise to a subset of features, simulating
something like a sensor recalibration, a new user segment, or an
upstream data pipeline change. Drift metrics should light up.

Usage:
    python simulate_traffic.py --url http://localhost:8000
    python simulate_traffic.py --url http://localhost:8000 --normal-requests 150 --drift-requests 150 --rate 10
"""
import argparse
import random
import sys
import time

import requests


def get_reference_rows(base_url: str, n: int = 50):
    resp = requests.get(f"{base_url}/reference", params={"n": n}, timeout=5)
    resp.raise_for_status()
    return resp.json()["features"]


def send_request(base_url: str, features: list[float]):
    try:
        resp = requests.post(f"{base_url}/predict", json={"features": features}, timeout=5)
        return resp.status_code
    except requests.RequestException as e:
        print(f"  request failed: {e}", file=sys.stderr)
        return None


def run_phase(label: str, base_url: str, n_requests: int, rate_per_sec: float, drifted: bool):
    print(f"\n=== Phase: {label} ({n_requests} requests) ===")
    ref_rows = get_reference_rows(base_url, n=100)

    for i in range(n_requests):
        row = list(random.choice(ref_rows))

        if drifted:
            # Shift a subset of features and inflate their variance,
            # simulating an upstream change in the input data.
            for j in range(len(row)):
                if j % 2 == 0:
                    row[j] = row[j] * 1.8 + 6.0 + random.gauss(0, 2.0)
        else:
            row = [v + random.gauss(0, 0.05) for v in row]

        status = send_request(base_url, row)
        if (i + 1) % 20 == 0:
            print(f"  sent {i + 1}/{n_requests} (last status: {status})")

        time.sleep(1.0 / rate_per_sec)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000", help="Base URL of the API")
    parser.add_argument("--normal-requests", type=int, default=150)
    parser.add_argument("--drift-requests", type=int, default=150)
    parser.add_argument("--rate", type=float, default=10, help="Requests per second")
    parser.add_argument("--skip-normal", action="store_true", help="Go straight to drifted traffic")
    args = parser.parse_args()

    if not args.skip_normal:
        run_phase("normal traffic (no drift)", args.url, args.normal_requests, args.rate, drifted=False)

    run_phase("drifted traffic", args.url, args.drift_requests, args.rate, drifted=True)

    print("\nDone. Check the Grafana dashboard — dataset_drift_share and "
          "dataset_drift_detected should have risen during the drifted phase.")


if __name__ == "__main__":
    main()
