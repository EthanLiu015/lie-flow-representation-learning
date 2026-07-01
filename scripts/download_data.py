"""Fetch point-in-time multi-asset data and build features.

Downloads the configs/data universe (ETF proxies + ^VIX) via yfinance, validates
the panel, builds backward-only stationary features, and caches both to
data/processed. Requires the `data` extra:  pip install -e '.[data]'
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data.ingest import download_prices, save_panel, validate_panel
from src.features.build import assert_no_lookahead, build_features

UNIVERSE = ["SPX", "TLT", "GLD", "HYG", "DXY", "VIX"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/processed", type=Path)
    ap.add_argument("--start", default="2004-01-01")
    ap.add_argument("--end", default="2024-12-31")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    print(f"downloading {UNIVERSE} {args.start}..{args.end}")
    prices = download_prices(UNIVERSE, args.start, args.end)
    report = validate_panel(prices)
    print("panel:", json.dumps(report, indent=2))

    save_panel(prices, args.out / "prices.parquet")
    print("verifying feature build has no look-ahead...")
    assert_no_lookahead(prices, build_features(prices))
    feats = build_features(prices)
    save_panel(feats, args.out / "features.parquet")
    print(f"features: {feats.shape[0]} rows x {feats.shape[1]} cols -> {args.out}")


if __name__ == "__main__":
    main()
