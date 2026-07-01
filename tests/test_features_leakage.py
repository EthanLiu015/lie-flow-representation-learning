"""Feature build must be backward-only (docs/data_splits.md §0).

Uses a synthetic price panel so no network is required.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.features.build import assert_no_lookahead, build_features


def _fake_prices(n=800, k=6, seed=0):
    rng = np.random.default_rng(seed)
    rets = rng.normal(0, 0.01, size=(n, k))
    prices = 100 * np.exp(np.cumsum(rets, axis=0))
    idx = pd.bdate_range("2010-01-01", periods=n)
    cols = ["SPX", "TLT", "GLD", "HYG", "DXY", "VIX"][:k]
    return pd.DataFrame(prices, index=idx, columns=cols)


def test_build_features_shapes_and_finite():
    px = _fake_prices()
    f = build_features(px)
    assert f.shape[0] > 0 and f.shape[1] > 0
    assert np.isfinite(f.values).all()
    assert f.index.is_monotonic_increasing


def test_features_no_lookahead():
    px = _fake_prices()
    # raises if a future price change alters any earlier feature row
    assert_no_lookahead(px, build_features(px))
