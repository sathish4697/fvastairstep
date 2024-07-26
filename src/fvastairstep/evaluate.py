"""Score every step at one lag: WMAPE, bias and paired FVA with block-bootstrap intervals.

FVA of a step is WMAPE(prior step) - WMAPE(step), in WMAPE points: positive means the step made
the forecast better. It is reported against the step before it and against the naive baseline.
All percentages are fractions here (0.10 is 10%); rendering turns them into percent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bootstrap import draw_indices, interval, resampled_wmape
from .domain import (
    BOOTSTRAP_BLOCK,
    BOOTSTRAP_RESAMPLES,
    DEFAULT_SEED,
    FAMILIES,
    STEPS,
    prior_step,
)
from .integrity import require_integrity
from .store import EvalFrame, SnapshotStore

Interval = tuple[float, float]


def wmape(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Sum of absolute errors over the sum of actuals."""
    return float(np.abs(actual - forecast).sum() / actual.sum())


def bias(actual: np.ndarray, forecast: np.ndarray) -> float:
    """Signed error over the sum of actuals; positive means over-forecast."""
    return float((forecast - actual).sum() / actual.sum())


def verdict(ci: Interval | None) -> str:
    """A step is harmful only when its interval excludes zero on the negative side."""
    if ci is None:
        return "n/a"
    lo, hi = ci
    if lo > 0:
        return "adds value"
    if hi < 0:
        return "harmful"
    return "not distinguishable from zero"


@dataclass(frozen=True)
class StepStats:
    step: str
    wmape: float
    bias: float
    bias_nonpromo: float  # bias on weeks without a promotion; NaN when there are none
    fva_prior: float | None
    fva_prior_ci: Interval | None
    fva_naive: float | None
    fva_naive_ci: Interval | None

    @property
    def verdict(self) -> str:
        return verdict(self.fva_prior_ci)


@dataclass(frozen=True)
class Scope:
    kind: str  # overall | family | family_customer
    family: str
    customer: str
    n_cells: int
    steps: tuple[StepStats, ...]

    def stats(self, step: str) -> StepStats:
        return next(s for s in self.steps if s.step == step)

    @property
    def label(self) -> str:
        parts = [p for p in (self.family, self.customer) if p != "All"]
        return " x ".join(parts) if parts else "All"


@dataclass
class Evaluation:
    lag: int
    n_cells: int
    n_weeks: int
    seed: int
    block_length: int
    resamples: int
    scopes: list[Scope]
    overall_draws: np.ndarray  # (resamples, steps): resampled WMAPE of the overall scope
    idx: np.ndarray  # (resamples, weeks): the resampled weeks shared by every statistic
    weeks: np.ndarray

    @property
    def overall(self) -> Scope:
        return self.scopes[0]

    def scope(self, kind: str, family: str = "All", customer: str = "All") -> Scope:
        for s in self.scopes:
            if (s.kind, s.family, s.customer) == (kind, family, customer):
                return s
        raise KeyError((kind, family, customer))

    def of_kind(self, kind: str) -> list[Scope]:
        return [s for s in self.scopes if s.kind == kind]

    def ranking(self) -> list[str]:
        """Steps from lowest to highest overall WMAPE."""
        return sorted(STEPS, key=lambda s: self.overall.stats(s).wmape)


def weekly_totals(
    frame: EvalFrame, mask: np.ndarray, week_pos: np.ndarray, n_weeks: int
) -> tuple[np.ndarray, np.ndarray]:
    """Per-week absolute error of every step, shape (weeks, steps), and per-week actual."""
    pos = week_pos[mask]
    abs_err = np.column_stack(
        [np.bincount(pos, weights=frame.abs_error(step)[mask], minlength=n_weeks) for step in STEPS]
    )
    actual = np.bincount(pos, weights=frame.actual[mask], minlength=n_weeks)
    return abs_err, actual


def _scope(
    frame: EvalFrame,
    mask: np.ndarray,
    kind: str,
    family: str,
    customer: str,
    week_pos: np.ndarray,
    idx: np.ndarray,
    n_weeks: int,
) -> tuple[Scope, np.ndarray]:
    abs_err, actual_w = weekly_totals(frame, mask, week_pos, n_weeks)
    draws = resampled_wmape(abs_err, actual_w, idx)
    actual = frame.actual[mask]
    regular = mask & ~frame.promo
    point = {s: wmape(actual, frame.forecast[s][mask]) for s in STEPS}
    col = {s: i for i, s in enumerate(STEPS)}

    stats = []
    for step in STEPS:
        prior = prior_step(step)
        fva_prior = ci_prior = fva_naive = ci_naive = None
        if prior is not None:
            fva_prior = point[prior] - point[step]
            ci_prior = interval(draws[:, col[prior]] - draws[:, col[step]])
        if step != "naive":
            fva_naive = point["naive"] - point[step]
            ci_naive = interval(draws[:, col["naive"]] - draws[:, col[step]])
        stats.append(
            StepStats(
                step=step,
                wmape=point[step],
                bias=bias(actual, frame.forecast[step][mask]),
                bias_nonpromo=(
                    bias(frame.actual[regular], frame.forecast[step][regular])
                    if regular.any()
                    else float("nan")
                ),
                fva_prior=fva_prior,
                fva_prior_ci=ci_prior,
                fva_naive=fva_naive,
                fva_naive_ci=ci_naive,
            )
        )
    return Scope(kind, family, customer, int(mask.sum()), tuple(stats)), draws


def evaluate_frame(
    frame: EvalFrame,
    *,
    seed: int = DEFAULT_SEED,
    block_length: int = BOOTSTRAP_BLOCK,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> Evaluation:
    """Score a frame overall, per family and per family x customer.

    The block length is capped at the number of weeks so a short fixture still evaluates.
    """
    weeks = np.unique(frame.week)
    week_pos = np.searchsorted(weeks, frame.week)
    block = min(block_length, len(weeks))
    idx = draw_indices(len(weeks), seed=seed, block_length=block, resamples=resamples)

    everything = np.ones(len(frame), dtype=bool)
    overall, overall_draws = _scope(
        frame, everything, "overall", "All", "All", week_pos, idx, len(weeks)
    )
    scopes = [overall]
    families = [f for f in FAMILIES if (frame.family == f).any()]
    for fam in families:
        mask = frame.family == fam
        scopes.append(_scope(frame, mask, "family", fam, "All", week_pos, idx, len(weeks))[0])
    for fam in families:
        for cust in dict.fromkeys(frame.customer[frame.family == fam]):
            mask = (frame.family == fam) & (frame.customer == cust)
            scope, _ = _scope(
                frame, mask, "family_customer", fam, str(cust), week_pos, idx, len(weeks)
            )
            scopes.append(scope)
    return Evaluation(
        lag=frame.lag,
        n_cells=len(frame),
        n_weeks=len(weeks),
        seed=seed,
        block_length=block,
        resamples=resamples,
        scopes=scopes,
        overall_draws=overall_draws,
        idx=idx,
        weeks=weeks,
    )


def evaluate(
    store: SnapshotStore,
    lag: int,
    *,
    seed: int = DEFAULT_SEED,
    block_length: int = BOOTSTRAP_BLOCK,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> Evaluation:
    """Check integrity, then score the store at `lag`. Raises `IntegrityError` on a violation."""
    require_integrity(store, lag)
    frame = store.eval_frame(lag)
    if len(frame) == 0:
        raise ValueError(f"no cells with a version at lag {lag}")
    return evaluate_frame(frame, seed=seed, block_length=block_length, resamples=resamples)
