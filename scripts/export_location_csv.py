from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from imd_data import extract_point_range


def main():
    p = argparse.ArgumentParser(description="Export a point time series from cached/fetched IMD Tmax files.")
    p.add_argument("--lat", type=float, required=True)
    p.add_argument("--lon", type=float, required=True)
    p.add_argument("--start", type=int, default=2010)
    p.add_argument("--end", type=int, default=2024)
    p.add_argument("--out", type=str, default="data/processed/location_tmax.csv")
    args = p.parse_args()

    df = extract_point_range(args.start, args.end, args.lat, args.lon, fetch_if_missing=True)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Saved {len(df):,} rows to {out}")


if __name__ == "__main__":
    main()
