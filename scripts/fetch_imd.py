from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from imd_data import fetch_tmax_year


def main():
    parser = argparse.ArgumentParser(
        description="Download official IMD annual maximum-temperature GRD files."
    )
    parser.add_argument("--start", type=int, required=True, help="Start year, >= 1951")
    parser.add_argument("--end", type=int, required=True, help="End year, <= 2024")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.start < 1951 or args.end > 2024 or args.start > args.end:
        raise SystemExit("Choose a year range within 1951..2024.")

    for year in range(args.start, args.end + 1):
        print(f"[{year}] downloading...")
        try:
            path = fetch_tmax_year(year, force=args.force)
            print(f"  saved: {path}")
        except Exception as exc:
            print(f"  FAILED: {exc}")


if __name__ == "__main__":
    main()
