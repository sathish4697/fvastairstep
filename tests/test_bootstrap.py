from __future__ import annotations

import numpy as np
import pytest

from fvastairstep.bootstrap import block_indices, draw_indices, interval, resampled_wmape
from fvastairstep.evaluate import evaluate


def test_same_seed_gives_identical_intervals(store):
    a = evaluate(store, 2, seed=11, resamples=400)
    b = evaluate(store, 2, seed=11, resamples=400)
    c = evaluate(store, 2, seed=12, resamples=400)
    assert [s.fva_prior_ci for s in a.overall.steps] == [s.fva_prior_ci for s in b.overall.steps]
    np.testing.assert_array_equal(a.idx, b.idx)
    assert a.overall.stats("sales").fva_prior_ci != c.overall.stats("sales").fva_prior_ci


def test_block_length_one_equals_an_iid_paired_bootstrap_reference():
    rng = np.random.default_rng(5)
    n_weeks, n_boot, seed = 30, 500, 123
    actual = rng.uniform(80, 120, n_weeks)
    err_prior = rng.uniform(5, 15, n_weeks)
    err_step = err_prior + rng.normal(0.5, 2.0, n_weeks)

    # Reference: plain loops over an i.i.d. resample of weeks, the same weeks for both steps.
    ref_rng = np.random.default_rng(seed)
    draws = ref_rng.integers(0, n_weeks, size=(n_boot, n_weeks))
    reference = []
    for weeks in draws:
        total = sum(actual[w] for w in weeks)
        reference.append(
            sum(err_prior[w] for w in weeks) / total - sum(err_step[w] for w in weeks) / total
        )

    idx = draw_indices(n_weeks, seed=seed, block_length=1, resamples=n_boot)
    wm = resampled_wmape(np.column_stack([err_prior, err_step]), actual, idx)
    np.testing.assert_allclose(wm[:, 0] - wm[:, 1], reference, rtol=1e-12)
    assert interval(wm[:, 0] - wm[:, 1]) == pytest.approx(
        (np.percentile(reference, 2.5), np.percentile(reference, 97.5))
    )


def test_blocks_are_runs_of_consecutive_weeks():
    idx = block_indices(23, 4, 300, np.random.default_rng(0))
    assert idx.shape == (300, 23)
    assert idx.min() >= 0 and idx.max() <= 22
    steps = np.diff(idx, axis=1)
    # Inside a block of 4 the next week is always the following one.
    inside = np.ones(22, dtype=bool)
    inside[3::4] = False
    assert (steps[:, inside] == 1).all()


def test_block_length_must_fit_the_series():
    with pytest.raises(ValueError, match="block length"):
        block_indices(10, 11, 5, np.random.default_rng(0))
    with pytest.raises(ValueError, match="block length"):
        block_indices(10, 0, 5, np.random.default_rng(0))


def test_blocks_widen_the_interval_for_serially_correlated_errors():
    rng = np.random.default_rng(2)
    n = 240
    noise = rng.normal(size=n)
    series = np.zeros(n)
    for t in range(1, n):
        series[t] = 0.85 * series[t - 1] + noise[t]
    err = (series - series.min() + 1.0)[:, None]
    actual = np.ones(n)

    def width(block: int) -> float:
        idx = draw_indices(n, seed=9, block_length=block, resamples=2000)
        lo, hi = interval(resampled_wmape(err, actual, idx)[:, 0])
        return hi - lo

    assert width(12) > 1.5 * width(1)


def test_paired_difference_is_tighter_than_two_independent_draws(ev2):
    """Both steps share the resampled weeks, so common week effects cancel in the difference."""
    draws = ev2.overall_draws
    planner, sales = draws[:, 2], draws[:, 3]
    independent = np.sqrt(planner.var() + sales.var())
    assert np.std(planner - sales) < 0.75 * independent
