"""Lag sensitivity: the same stairstep at two lags, with step-ranking reversals flagged.

Scored at lag 0 a late step can look best because it saw almost the whole outcome; scored at the
frozen horizon it may not. A reversal is a pair of steps whose order by WMAPE differs between the
two lags; each reversal carries the paired bootstrap interval of the WMAPE difference at each lag.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .bootstrap import interval
from .domain import (
    BOOTSTRAP_BLOCK,
    BOOTSTRAP_RESAMPLES,
    DEFAULT_SEED,
    STEP_ORDER,
    STEPS,
)
from .evaluate import Evaluation, Interval, evaluate
from .store import SnapshotStore


@dataclass(frozen=True)
class PairGap:
    """WMAPE(second) - WMAPE(first) at one lag: positive means `first` is the more accurate."""

    lag: int
    gap: float
    ci: Interval


@dataclass(frozen=True)
class Reversal:
    first: str
    second: str
    early: PairGap  # at the first lag
    late: PairGap  # at the second lag

    @property
    def winner_early(self) -> str:
        return self.first if self.early.gap > 0 else self.second

    @property
    def winner_late(self) -> str:
        return self.first if self.late.gap > 0 else self.second


@dataclass
class LagComparison:
    lags: tuple[int, int]
    evaluations: dict[int, Evaluation]
    ranks: dict[int, dict[str, int]]
    reversals: list[Reversal]

    def best(self, lag: int) -> str:
        return min(self.ranks[lag], key=self.ranks[lag].__getitem__)


def _gap(ev: Evaluation, a: str, b: str) -> PairGap:
    col = {s: i for i, s in enumerate(STEPS)}
    point = ev.overall.stats(b).wmape - ev.overall.stats(a).wmape
    draws = ev.overall_draws[:, col[b]] - ev.overall_draws[:, col[a]]
    return PairGap(ev.lag, point, interval(draws))


def compare_evaluations(a: Evaluation, b: Evaluation) -> LagComparison:
    ranks = {}
    for ev in (a, b):
        ranks[ev.lag] = {step: i + 1 for i, step in enumerate(ev.ranking())}
    reversals = []
    for first, second in combinations(sorted(STEPS, key=STEP_ORDER.__getitem__), 2):
        early, late = _gap(a, first, second), _gap(b, first, second)
        if np.sign(early.gap) != np.sign(late.gap):
            reversals.append(Reversal(first, second, early, late))
    return LagComparison((a.lag, b.lag), {a.lag: a, b.lag: b}, ranks, reversals)


def compare_lags(
    store: SnapshotStore,
    lags: tuple[int, int],
    *,
    seed: int = DEFAULT_SEED,
    block_length: int = BOOTSTRAP_BLOCK,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> LagComparison:
    if len(set(lags)) != 2:
        raise ValueError("compare-lags needs two different lags")
    evs = [
        evaluate(store, lag, seed=seed, block_length=block_length, resamples=resamples)
        for lag in lags
    ]
    return compare_evaluations(evs[0], evs[1])
