from __future__ import annotations

import numpy as np

from fvastairstep.naive import naive_forecast


def history(n_weeks: int = 70) -> np.ndarray:
    """One series whose actual in week w is 100 + w."""
    return (100.0 + np.arange(n_weeks))[None, :]


def test_same_week_last_year_when_available():
    assert naive_forecast(history(), target_week=60, creation_week=58)[0] == 108.0


def test_moving_average_fallback_in_the_first_year():
    # Target 30, created in week 28: no week 30 - 52 exists, so average weeks 24..27.
    assert naive_forecast(history(), target_week=30, creation_week=28)[0] == np.mean(
        [124, 125, 126, 127]
    )


def test_fallback_when_last_years_week_is_not_yet_known():
    # Same week last year is week 5, but a version created in week 5 cannot see it.
    assert naive_forecast(history(), target_week=57, creation_week=5)[0] == np.mean(
        [101, 102, 103, 104]
    )


def test_short_history_averages_what_exists():
    assert naive_forecast(history(), target_week=3, creation_week=2)[0] == 100.5


def test_no_history_is_nan():
    assert np.isnan(naive_forecast(history(), target_week=3, creation_week=0)[0])


def test_no_look_ahead():
    base = history()
    changed = base.copy()
    changed[0, 58:] = 9999.0  # weeks the version created in week 58 cannot know
    assert naive_forecast(base, 60, 58)[0] == naive_forecast(changed, 60, 58)[0]
    changed[0, 56:58] = 9999.0  # inside the 4-week window of a fallback forecast
    assert naive_forecast(base, 30, 28)[0] == naive_forecast(changed, 30, 28)[0]
    near = base.copy()
    near[0, 27] = 9999.0
    assert naive_forecast(base, 30, 28)[0] != naive_forecast(near, 30, 28)[0]


def test_vectorised_over_series():
    a = np.vstack([np.arange(70.0), np.arange(70.0) * 2])
    np.testing.assert_array_equal(naive_forecast(a, 60, 58), [8.0, 16.0])
