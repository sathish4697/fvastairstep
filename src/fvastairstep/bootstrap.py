"""Moving-block bootstrap over weeks, with the resampled weeks shared between steps.

Weekly forecast errors are correlated (a promotion miss, a seasonal drift and a stale override all
persist for several weeks), so resampling weeks one at a time would give intervals that are too
narrow. Blocks of consecutive weeks keep that dependence. Every statistic for one resample is
computed on the same resampled weeks for every step, which makes differences between steps paired.
"""

from __future__ import annotations

import numpy as np

from .domain import BOOTSTRAP_BLOCK, BOOTSTRAP_RESAMPLES


def block_indices(
    n_weeks: int, block_length: int, resamples: int, rng: np.random.Generator
) -> np.ndarray:
    """Week indices for each resample, shape (resamples, n_weeks).

    Each resample concatenates blocks of `block_length` consecutive weeks, starting at a uniformly
    drawn week in 0 .. n_weeks - block_length, and is cut to n_weeks. A block length of 1 is the
    ordinary i.i.d. bootstrap.
    """
    if not 1 <= block_length <= n_weeks:
        raise ValueError(f"block length must be between 1 and {n_weeks}, got {block_length}")
    n_blocks = -(-n_weeks // block_length)
    starts = rng.integers(0, n_weeks - block_length + 1, size=(resamples, n_blocks))
    idx = starts[:, :, None] + np.arange(block_length)[None, None, :]
    return idx.reshape(resamples, -1)[:, :n_weeks]


def draw_indices(
    n_weeks: int,
    *,
    seed: int,
    block_length: int = BOOTSTRAP_BLOCK,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> np.ndarray:
    return block_indices(n_weeks, block_length, resamples, np.random.default_rng(seed))


def resampled_wmape(abs_err: np.ndarray, actual: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """WMAPE of every step on every resample.

    `abs_err` is (weeks, steps) with the absolute error summed over the cells of each week,
    `actual` the actual summed the same way. Returns (resamples, steps).
    """
    return abs_err[idx].sum(axis=1) / actual[idx].sum(axis=1)[:, None]


def interval(draws: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of bootstrap draws."""
    tail = (1.0 - level) / 2.0 * 100.0
    lo, hi = np.percentile(draws, [tail, 100.0 - tail])
    return float(lo), float(hi)
