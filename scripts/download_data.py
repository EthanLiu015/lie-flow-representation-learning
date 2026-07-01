"""Fetch point-in-time multi-asset data (Phase 1 stub).

Real implementation pulls the configs/data/multiasset universe with publication
lags applied to macro series (docs/data_splits.md §6). For now this documents the
contract and writes nothing, so the pipeline scaffold runs end-to-end.
"""

from __future__ import annotations

import argparse
from pathlib import Path

UNIVERSE = ["SPX", "TLT", "GLD", "HYG", "DXY", "VIX"]
MACRO = ["CPI", "UNRATE", "T10Y2Y", "BAA10Y"]  # lagged to real release date


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw", type=Path)
    ap.add_argument("--start", default="2004-01-01")
    ap.add_argument("--end", default="2024-12-31")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"[stub] would fetch {UNIVERSE} + macro {MACRO}")
    print(f"[stub] range {args.start}..{args.end} -> {args.out}")
    print("[stub] TODO: implement PIT-aligned ingest (Phase 1).")


if __name__ == "__main__":
    main()
