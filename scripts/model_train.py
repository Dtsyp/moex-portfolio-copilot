"""Train and evaluate the pinned HW3 development experiment using local data."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from moex_portfolio.model_run import run_experiment  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-repeat",
        action="store_true",
        help="Refit every fold twice and compare all scores and choices.",
    )
    args = parser.parse_args()
    run = run_experiment(
        ROOT, ROOT / "reports/modeling", ROOT / "data/modeling", args.verify_repeat
    )
    print(
        f"Completed {run['outer_months']} months per horizon. Public metrics: reports/modeling/metrics.csv"
    )
    print(f"Local models and OOF: data/modeling/{run['private_run_id']}")


if __name__ == "__main__":
    main()
