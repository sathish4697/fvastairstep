"""The text report: stairstep at the frozen lag, lag sensitivity, override analysis, segments."""

from __future__ import annotations

from .domain import BOOTSTRAP_BLOCK, BOOTSTRAP_RESAMPLES, DEFAULT_SEED, FROZEN_LAG
from .evaluate import Evaluation, evaluate
from .lags import compare_evaluations
from .overrides import build_override_log, summarise
from .render import (
    lag_table,
    override_table,
    reversal_lines,
    segment_table,
    stairstep_table,
)
from .store import SnapshotStore


def _method(ev: Evaluation) -> str:
    return (
        f"{ev.n_cells:,} cells over {ev.n_weeks} weeks; moving-block bootstrap, block length "
        f"{ev.block_length}, {ev.resamples:,} resamples, seed {ev.seed}"
    )


def build_report(
    store: SnapshotStore,
    *,
    frozen_lag: int = FROZEN_LAG,
    compare_with: int = 0,
    seed: int = DEFAULT_SEED,
    block_length: int = BOOTSTRAP_BLOCK,
    resamples: int = BOOTSTRAP_RESAMPLES,
) -> str:
    kw = {"seed": seed, "block_length": block_length, "resamples": resamples}
    frozen = evaluate(store, frozen_lag, **kw)
    other = evaluate(store, compare_with, **kw)
    cmp = compare_evaluations(other, frozen)
    log = build_override_log(store.eval_frame(frozen_lag))

    parts = [
        "# Forecast value added report",
        "",
        f"Integrity checks passed. {_method(frozen)}.",
        "",
        f"## Stairstep at lag {frozen_lag} (frozen horizon)",
        "",
        "```",
        stairstep_table(frozen),
        "```",
        "",
        f"## Lag {compare_with} versus lag {frozen_lag}",
        "",
        "```",
        lag_table(cmp),
        "",
        *reversal_lines(cmp),
        "```",
        "",
        f"## Sales overrides at lag {frozen_lag}",
        "",
        "```",
        override_table(summarise(log, frozen)),
        "```",
        "",
        f"## Family x customer at lag {frozen_lag}",
        "",
        "```",
        segment_table(frozen),
        "```",
        "",
    ]
    return "\n".join(parts)
