"""Leakage guarantees for the walk-forward splitter (docs/data_splits.md §7).

These tests are the credibility artifact: they prove no future data leaks into
training. A reviewer who sees them green trusts the rest.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.data.splits import SampleGeometry, WalkForwardSplitter, footprint

N_ROWS = 3000
GEOM = SampleGeometry(L=60, delta=5, h=21)
BUFFER = 5


def make_splitter(scheme="expanding", **kw):
    return WalkForwardSplitter(
        GEOM, n_folds=5, test_width=252, embargo_buffer=BUFFER, scheme=scheme, **kw
    )


def _spans(anchors, geom):
    return [footprint(int(t), geom) for t in anchors]


def test_footprint_no_overlap():
    """No train footprint intersects any test footprint."""
    for fold in make_splitter().split(N_ROWS):
        train_spans = _spans(fold.train, GEOM)
        test_lo = min(lo for lo, _ in _spans(fold.test, GEOM))
        # every train footprint must end strictly before earliest test footprint
        assert all(hi < test_lo for _, hi in train_spans)


def test_embargo_gap():
    """Gap between last train footprint and first test footprint >= g."""
    g = GEOM.gap(BUFFER)
    for fold in make_splitter().split(N_ROWS):
        if fold.train.size == 0:
            continue
        train_top = max(hi for _, hi in _spans(fold.train, GEOM))
        test_bottom = min(lo for lo, _ in _spans(fold.test, GEOM))
        assert test_bottom - train_top > g


def test_transition_no_straddle():
    """No LieFlow transition (t, t+delta) with t in train and t+delta in test region."""
    for fold in make_splitter().split(N_ROWS):
        test_rows = set()
        for lo, hi in _spans(fold.test, GEOM):
            test_rows.update(range(lo, hi + 1))
        for t in fold.train:
            assert (int(t) + GEOM.delta) not in test_rows


def test_label_horizon_purged():
    """No train label window [t+1, t+h] reaches into the test footprint region."""
    for fold in make_splitter().split(N_ROWS):
        test_bottom = min(lo for lo, _ in _spans(fold.test, GEOM))
        for t in fold.train:
            assert int(t) + GEOM.h < test_bottom


def test_walkforward_monotonic():
    """Train blocks grow forward; test blocks are ordered and non-overlapping."""
    folds = make_splitter().split(N_ROWS)
    ends = [f.train_end for f in folds]
    starts = [f.test_start for f in folds]
    assert ends == sorted(ends)
    assert starts == sorted(starts)
    for a, b in zip(folds, folds[1:]):
        assert a.test_stop <= b.test_start


def test_no_test_anchor_reuse():
    """Test blocks are disjoint across folds (each OOS point scored once)."""
    seen: set[int] = set()
    for fold in make_splitter().split(N_ROWS):
        cur = set(int(t) for t in fold.test)
        assert seen.isdisjoint(cur)
        seen |= cur


def test_rolling_train_bounded():
    """Rolling scheme keeps train length bounded by rolling_train_width."""
    sp = make_splitter(scheme="rolling", rolling_train_width=500)
    for fold in sp.split(N_ROWS):
        assert fold.train.size <= 500


def test_raises_when_series_too_short():
    with pytest.raises(ValueError):
        make_splitter().split(300)
