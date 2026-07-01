"""Leakage-safe walk-forward splitter.

Implements docs/data_splits.md: footprint model, purge + embargo, expanding /
rolling walk-forward. Every experiment consumes folds from here so leakage is
impossible by construction, not by vigilance.

Sample geometry (all in row-index space, one row per bar):
    feature span    [t - L + 1, t]
    transition span [t, t + delta]        # LieFlow displacement (z_t, z_{t+delta})
    label span      [t + 1, t + h]         # forecast horizon
    footprint       [t - L + 1, t + H]     with H = max(delta, h)

Two anchors share information iff their footprints intersect. Purge removes train
anchors whose footprint reaches the test footprint; embargo enforces an extra gap
g = max(L, delta, h) + buffer so serial correlation cannot smuggle information.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SampleGeometry:
    """Windowing that defines a sample's information footprint."""

    L: int  # feature lookback
    delta: int  # transition horizon (LieFlow)
    h: int  # label / forecast horizon

    def __post_init__(self) -> None:
        if min(self.L, self.delta, self.h) < 1:
            raise ValueError("L, delta, h must all be >= 1")

    @property
    def H(self) -> int:
        """Forward reach of a footprint = max(delta, h)."""
        return max(self.delta, self.h)

    def gap(self, buffer: int) -> int:
        """Embargo gap g = max(L, delta, h) + buffer."""
        return max(self.L, self.delta, self.h) + buffer

    def valid_anchors(self, n_rows: int) -> np.ndarray:
        """Anchors whose full footprint fits inside [0, n_rows)."""
        lo = self.L - 1  # need t - L + 1 >= 0
        hi = n_rows - 1 - self.H  # need t + H <= n_rows - 1
        if hi < lo:
            return np.empty(0, dtype=int)
        return np.arange(lo, hi + 1, dtype=int)


def footprint(t: int, geom: SampleGeometry) -> tuple[int, int]:
    """Inclusive [low, high] row span an anchor depends on."""
    return t - geom.L + 1, t + geom.H


@dataclass(frozen=True)
class Fold:
    """One walk-forward fold. Indices are anchor row positions (already purged)."""

    train: np.ndarray
    test: np.ndarray
    train_end: int  # first row index NOT in train region (pre-purge boundary)
    test_start: int  # first anchor of the test block
    test_stop: int  # one past last anchor of the test block


class WalkForwardSplitter:
    """Expanding- or rolling-window walk-forward with purge + embargo.

    Parameters
    ----------
    geom : SampleGeometry
    n_folds : number of out-of-sample folds.
    test_width : anchors per test block (e.g. 252 ~= 1yr daily).
    embargo_buffer : extra days added to the embargo gap.
    scheme : "expanding" (train grows) or "rolling" (fixed-length train).
    rolling_train_width : train anchors when scheme == "rolling".
    """

    def __init__(
        self,
        geom: SampleGeometry,
        n_folds: int = 5,
        test_width: int = 252,
        embargo_buffer: int = 5,
        scheme: str = "expanding",
        rolling_train_width: int | None = None,
    ) -> None:
        if scheme not in ("expanding", "rolling"):
            raise ValueError("scheme must be 'expanding' or 'rolling'")
        if scheme == "rolling" and rolling_train_width is None:
            raise ValueError("rolling scheme requires rolling_train_width")
        self.geom = geom
        self.n_folds = n_folds
        self.test_width = test_width
        self.embargo_buffer = embargo_buffer
        self.scheme = scheme
        self.rolling_train_width = rolling_train_width

    def _purge_embargo(self, train: np.ndarray, test_start: int) -> np.ndarray:
        """Keep train anchors whose footprint top clears the test footprint
        bottom by at least the embargo gap g.

        keep i  <=>  footprint_top(i) + g < footprint_bottom(test_start)
                     (i + H) + g < (test_start - L + 1)
        """
        g = self.geom.gap(self.embargo_buffer)
        test_fp_bottom = test_start - self.geom.L + 1
        keep = train + self.geom.H + g < test_fp_bottom
        return train[keep]

    def split(self, n_rows: int) -> list[Fold]:
        anchors = self.geom.valid_anchors(n_rows)
        if anchors.size == 0:
            raise ValueError("no valid anchors; series too short for geometry")

        n = anchors.size
        need = self.n_folds * self.test_width
        if need >= n:
            raise ValueError(
                f"need {need} test anchors but only {n} valid anchors exist; "
                "reduce n_folds/test_width or extend data"
            )
        initial_train = n - need  # anchors reserved for the first train block

        folds: list[Fold] = []
        for f in range(self.n_folds):
            train_hi = initial_train + f * self.test_width  # exclusive, anchor pos
            test_lo = train_hi
            test_hi = test_lo + self.test_width

            train_pos = np.arange(0, train_hi)
            if self.scheme == "rolling":
                lo = max(0, train_hi - self.rolling_train_width)
                train_pos = np.arange(lo, train_hi)
            test_pos = np.arange(test_lo, test_hi)

            train_anchors = anchors[train_pos]
            test_anchors = anchors[test_pos]
            test_start_anchor = int(test_anchors[0])

            train_anchors = self._purge_embargo(train_anchors, test_start_anchor)

            folds.append(
                Fold(
                    train=train_anchors,
                    test=test_anchors,
                    train_end=int(anchors[train_hi - 1]) + 1,
                    test_start=test_start_anchor,
                    test_stop=int(test_anchors[-1]) + 1,
                )
            )
        return folds
