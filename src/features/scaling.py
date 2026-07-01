"""Train-only scaler.

Fit statistics come exclusively from training rows, then are applied forward to
test rows unchanged. Guards preprocessing leakage (docs/data_splits.md §4).
"""

from __future__ import annotations

import numpy as np


class TrainOnlyScaler:
    """Standardize features using train-row statistics only.

    fit() records mean/std from the given (train) rows. transform() applies them
    to any rows. Test data can never influence the fitted statistics.
    """

    def __init__(self, eps: float = 1e-8) -> None:
        self.eps = eps
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, x_train: np.ndarray) -> "TrainOnlyScaler":
        x = np.asarray(x_train, dtype=float)
        self.mean_ = x.mean(axis=0)
        self.std_ = x.std(axis=0)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("scaler not fitted")
        x = np.asarray(x, dtype=float)
        return (x - self.mean_) / (self.std_ + self.eps)

    def fit_transform(self, x_train: np.ndarray) -> np.ndarray:
        return self.fit(x_train).transform(x_train)
