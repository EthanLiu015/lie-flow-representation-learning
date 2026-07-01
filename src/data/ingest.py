"""Real multi-asset ingest via yfinance (point-in-time-aware).

Free daily OHLCV for liquid ETFs + ^VIX. Uses only information available at each
bar's close: features are built backward-only downstream, and macro (if added)
is lagged to publication. No survivorship handling needed for these long-lived
liquid instruments (stated bias in README).

ETF proxies for the configs/data universe:
    SPX->SPY  TLT->TLT  GLD->GLD  HYG->HYG  DXY->UUP  VIX->^VIX
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TICKER_MAP = {
    "SPX": "SPY",
    "TLT": "TLT",
    "GLD": "GLD",
    "HYG": "HYG",
    "DXY": "UUP",
    "VIX": "^VIX",
}


def download_prices(
    universe: list[str],
    start: str = "2004-01-01",
    end: str = "2024-12-31",
) -> pd.DataFrame:
    """Adjusted-close panel indexed by date, columns = universe names.

    Requires `yfinance` (extra dependency). Import is local so the rest of the
    package has no hard dependency on it.
    """
    import yfinance as yf

    tickers = [TICKER_MAP[u] for u in universe]
    raw = yf.download(
        tickers, start=start, end=end, auto_adjust=True, progress=False
    )
    close = raw["Close"] if "Close" in raw else raw
    close = close.rename(columns={v: k for k, v in TICKER_MAP.items()})
    close = close[universe].dropna(how="all").sort_index()
    return close


def save_panel(df: pd.DataFrame, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out)
    return out


def load_panel(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)


def validate_panel(df: pd.DataFrame) -> dict:
    """Cheap integrity checks; raise on the ones that would corrupt experiments."""
    if df.index.has_duplicates:
        raise ValueError("duplicate dates in panel")
    if not df.index.is_monotonic_increasing:
        raise ValueError("panel index not sorted ascending")
    if (df <= 0).any().any():
        raise ValueError("non-positive prices present")
    return {
        "rows": int(len(df)),
        "cols": list(df.columns),
        "start": str(df.index.min().date()),
        "end": str(df.index.max().date()),
        "max_gap_days": int(df.index.to_series().diff().dt.days.max()),
        "nan_frac": float(df.isna().mean().mean()),
    }
