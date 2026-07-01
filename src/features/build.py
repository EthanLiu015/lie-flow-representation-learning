"""Stationary, backward-only market-state features (docs/data_splits.md §0).

Every feature at bar t uses only data up to and including t. No centered windows,
no forward fill from the future. Output feeds the encoder as s_t.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_features(
    prices: pd.DataFrame,
    vol_windows: tuple[int, ...] = (5, 21, 63),
    corr_window: int = 63,
    mom_windows: tuple[int, ...] = (21, 63),
) -> pd.DataFrame:
    """Return a per-date feature frame (rows aligned to prices.index).

    Features (all backward-looking):
      * log returns per asset
      * realized vol over several windows (rolling std of returns, past only)
      * cross-sectional dispersion of returns (regime breadth proxy)
      * average pairwise correlation over corr_window (risk-on/off proxy)
      * momentum (trailing cumulative return) over several windows
    """
    rets = np.log(prices).diff()
    feats: dict[str, pd.Series] = {}

    for col in rets.columns:
        feats[f"ret_{col}"] = rets[col]
        for w in vol_windows:
            feats[f"vol{w}_{col}"] = rets[col].rolling(w).std()
        for w in mom_windows:
            feats[f"mom{w}_{col}"] = rets[col].rolling(w).sum()

    feats["xs_dispersion"] = rets.std(axis=1)  # cross-sectional, same-t only

    # average pairwise correlation over a trailing window
    avg_corr = (
        rets.rolling(corr_window)
        .corr()
        .groupby(level=0)
        .apply(lambda m: m.values[np.triu_indices_from(m.values, k=1)].mean())
    )
    feats["avg_corr"] = avg_corr.reindex(rets.index)

    df = pd.DataFrame(feats, index=prices.index)
    return df.dropna()


def assert_no_lookahead(prices: pd.DataFrame, features: pd.DataFrame) -> None:
    """Perturbing a future price must not change any earlier feature row."""
    ref = build_features(prices)
    t_mid = len(prices) // 2
    perturbed = prices.copy()
    perturbed.iloc[t_mid + 5 :] *= 1.5  # corrupt the future
    recomputed = build_features(perturbed)

    common = ref.index[: ref.index.get_loc(prices.index[t_mid])]
    a = ref.loc[common]
    b = recomputed.reindex(a.index).loc[a.index]
    if not np.allclose(a.values, b.values, equal_nan=True):
        raise AssertionError("feature build leaks future information")
