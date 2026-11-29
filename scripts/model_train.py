"""Train and evaluate the pinned HW3 development experiment from the pinned HW2 snapshot."""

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
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--offline",
        dest="offline",
        action="store_true",
        help="Restore missing processed tables from the local raw cache (default).",
    )
    source.add_argument(
        "--online",
        dest="offline",
        action="store_false",
        help="Allow fetching missing raw responses when the pinned processed collection is absent.",
    )
    parser.set_defaults(offline=True)
    args = parser.parse_args()
    run = run_experiment(
        ROOT,
        ROOT / "reports/modeling",
        ROOT / "data/modeling",
        args.verify_repeat,
        offline=args.offline,
    )
    print(
        f"Completed {run['outer_months']} months per horizon. Public metrics: reports/modeling/metrics.csv"
    )
    print(f"Local models and OOF: data/modeling/{run['private_run_id']}")


if __name__ == "__main__":
    main()
