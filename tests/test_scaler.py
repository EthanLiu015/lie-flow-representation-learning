"""Preprocessing-leakage guard (docs/data_splits.md §4)."""

from __future__ import annotations

import numpy as np

from src.features import TrainOnlyScaler


def test_scaler_train_only():
    """Perturbing test rows must not change fitted statistics or train transform."""
    rng = np.random.default_rng(0)
    x_train = rng.normal(size=(500, 6))
    x_test = rng.normal(size=(200, 6))

    sc = TrainOnlyScaler().fit(x_train)
    mean_before = sc.mean_.copy()
    train_scaled_before = sc.transform(x_train)

    # Corrupt test data wildly; refit must not be triggered, stats must hold.
    x_test_corrupt = x_test + 1e6
    _ = sc.transform(x_test_corrupt)

    assert np.array_equal(sc.mean_, mean_before)
    assert np.allclose(sc.transform(x_train), train_scaled_before)


def test_scaler_standardizes_train():
    rng = np.random.default_rng(1)
    x = rng.normal(loc=3.0, scale=2.0, size=(1000, 4))
    z = TrainOnlyScaler().fit_transform(x)
    assert np.allclose(z.mean(axis=0), 0.0, atol=1e-6)
    assert np.allclose(z.std(axis=0), 1.0, atol=1e-3)
