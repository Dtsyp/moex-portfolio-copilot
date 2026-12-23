"""Verify the selected HW3 models and start the local HTTP service."""

import argparse
import logging
import sys
from pathlib import Path

import uvicorn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["demo", "historical"], required=True)
    parser.add_argument("--month", metavar="YYYY-MM", help="Default: final HW3 month")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)

    from moex_portfolio.api import create_app
    from moex_portfolio.inference import prepare

    try:
        app = create_app(prepare(ROOT, args.mode, args.month))
    except Exception as exc:
        parser.exit(1, f"Cannot prepare {args.mode} service: {exc}\n")
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000,
        workers=1,
        access_log=False,
        proxy_headers=False,
    )


if __name__ == "__main__":
    main()
