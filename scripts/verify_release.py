"""Check a model pair against every HW3 out-of-fold prediction of its month."""

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["demo", "historical"], required=True)
    parser.add_argument("--month", metavar="YYYY-MM", help="Default: final HW3 month")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    from moex_portfolio.inference import verify_release

    try:
        verify_release(ROOT, args.mode, args.month)
    except Exception as exc:
        parser.exit(1, f"Cannot verify {args.mode} release: {exc}\n")


if __name__ == "__main__":
    main()
