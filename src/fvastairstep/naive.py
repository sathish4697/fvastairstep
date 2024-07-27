"""Naive baseline: same week last year, with a 4-week moving average when that is unavailable."""

from __future__ import annotations

import numpy as np

SEASON = 52
WINDOW = 4


def naive_forecast(
    actuals: np.ndarray,
    target_week: int,
    creation_week: int,
    *,
    season: int = SEASON,
    window: int = WINDOW,
) -> np.ndarray:
    """Naive forecast for one target week, using only actuals known when the version is created.

    `actuals` has shape (n_series, n_weeks). The actual of week w is known from week w + 1, so a
    version created in week c may use weeks 0 .. c - 1. The forecast is the actual of the same week
    last year when that week exists and is known; otherwise the mean of the last `window` known
    weeks (fewer if the history is shorter). With no history at all the result is NaN.
    """
    actuals = np.atleast_2d(np.asarray(actuals, dtype=float))
    last_year = target_week - season
    if 0 <= last_year < creation_week:
        return actuals[:, last_year].copy()
    start = max(0, creation_week - window)
    if creation_week <= start or creation_week > actuals.shape[1]:
        return np.full(actuals.shape[0], np.nan)
    return actuals[:, start:creation_week].mean(axis=1)
