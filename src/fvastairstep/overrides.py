"""Sales override analysis: which overrides moved the forecast toward the actual, and which away.

An override is a cell where the sales version differs from the planner version. It is classified
up or down, by size relative to the planner value, and as a hit when the sales value is closer to
the actual than the planner value was.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bootstrap import interval
from .domain import LARGE_OVERRIDE, MATERIAL_OVERRIDE
from .evaluate import Evaluation, Interval
from .store import EvalFrame

SIZE_CLASSES = ("<10%", "10-25%", ">=25%")
DIRECTIONS = ("up", "down")


@dataclass(frozen=True)
class OverrideLog:
    """One row per override, in the order of the evaluation frame."""

    lag: int
    cell: np.ndarray  # row of the override in the evaluation frame
    sku: np.ndarray
    family: np.ndarray
    customer: np.ndarray
    key_account: np.ndarray
    week: np.ndarray
    promo: np.ndarray
    planner: np.ndarray
    sales: np.ndarray
    consensus: np.ndarray
    actual: np.ndarray
    direction: np.ndarray
    pct_change: np.ndarray
    size_class: np.ndarray
    toward_actual: np.ndarray
    planner_abs_error: np.ndarray
    sales_abs_error: np.ndarray

    def __len__(self) -> int:
        return len(self.cell)


def size_class(pct: np.ndarray) -> np.ndarray:
    """Size of an override as a share of the planner value."""
    magnitude = np.abs(pct)
    return np.where(
        magnitude >= LARGE_OVERRIDE,
        SIZE_CLASSES[2],
        np.where(magnitude >= MATERIAL_OVERRIDE, SIZE_CLASSES[1], SIZE_CLASSES[0]),
    )


def build_override_log(frame: EvalFrame) -> OverrideLog:
    planner, sales = frame.forecast["planner"], frame.forecast["sales"]
    cell = np.flatnonzero(sales != planner)
    p, s, a = planner[cell], sales[cell], frame.actual[cell]
    pct = (s - p) / p
    return OverrideLog(
        lag=frame.lag,
        cell=cell,
        sku=frame.sku[cell],
        family=frame.family[cell],
        customer=frame.customer[cell],
        key_account=frame.key_account[cell],
        week=frame.week[cell],
        promo=frame.promo[cell],
        planner=p,
        sales=s,
        consensus=frame.forecast["consensus"][cell],
        actual=a,
        direction=np.where(s > p, "up", "down"),
        pct_change=pct,
        size_class=size_class(pct),
        toward_actual=np.abs(s - a) < np.abs(p - a),
        planner_abs_error=np.abs(p - a),
        sales_abs_error=np.abs(s - a),
    )


@dataclass(frozen=True)
class OverrideStats:
    direction: str  # up | down | all
    size_class: str  # a SIZE_CLASSES value or "all"
    count: int
    hit_rate: float
    hit_rate_ci: Interval
    fva: float  # WMAPE(planner) - WMAPE(sales) on the overridden cells, in WMAPE points
    fva_ci: Interval

    @property
    def verdict(self) -> str:
        if self.fva_ci[0] > 0:
            return "improves"
        if self.fva_ci[1] < 0:
            return "damages"
        return "not distinguishable from zero"


def _stats(log: OverrideLog, mask: np.ndarray, ev: Evaluation, direction: str, size: str):
    n_weeks = len(ev.weeks)
    pos = np.searchsorted(ev.weeks, log.week[mask])

    def per_week(values: np.ndarray) -> np.ndarray:
        return np.bincount(pos, weights=values, minlength=n_weeks)

    hits = per_week(log.toward_actual[mask].astype(float))
    count = per_week(np.ones(mask.sum()))
    err_planner = per_week(log.planner_abs_error[mask])
    err_sales = per_week(log.sales_abs_error[mask])
    actual = per_week(log.actual[mask])

    idx = ev.idx
    with np.errstate(invalid="ignore", divide="ignore"):
        hit_draws = hits[idx].sum(axis=1) / count[idx].sum(axis=1)
        fva_draws = (err_planner[idx].sum(axis=1) - err_sales[idx].sum(axis=1)) / actual[idx].sum(
            axis=1
        )
    n = int(mask.sum())
    fva = float((err_planner.sum() - err_sales.sum()) / actual.sum()) if n else float("nan")
    return OverrideStats(
        direction=direction,
        size_class=size,
        count=n,
        hit_rate=float(hits.sum() / n) if n else float("nan"),
        hit_rate_ci=interval(hit_draws[np.isfinite(hit_draws)]) if n else (np.nan, np.nan),
        fva=fva,
        fva_ci=interval(fva_draws[np.isfinite(fva_draws)]) if n else (np.nan, np.nan),
    )


def summarise(log: OverrideLog, ev: Evaluation) -> list[OverrideStats]:
    """Hit rate and FVA for all overrides, each direction, and each direction x size class.

    Intervals use the evaluation's resampled weeks, so they are paired with the stairstep.
    """
    everything = np.ones(len(log), dtype=bool)
    rows = [_stats(log, everything, ev, "all", "all")]
    for direction in DIRECTIONS:
        in_dir = log.direction == direction
        rows.append(_stats(log, in_dir, ev, direction, "all"))
        for size in SIZE_CLASSES:
            mask = in_dir & (log.size_class == size)
            if mask.any():
                rows.append(_stats(log, mask, ev, direction, size))
    return rows
