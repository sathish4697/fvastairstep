"""Write the three CSV extracts the Tableau workbook reads."""

from __future__ import annotations

import csv
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from .domain import STEP_ORDER, STEPS, prior_step
from .evaluate import Evaluation, Scope, evaluate_frame
from .integrity import require_integrity
from .overrides import build_override_log
from .registry import CSV_FILES, EXPORT_SCHEMAS
from .store import EvalFrame, SnapshotStore

DEFAULT_EXPORT_LAGS = (0, 2)


def _write(path: Path, name: str, columns: Sequence[Iterable]) -> int:
    header = [c for c, _ in EXPORT_SCHEMAS[name]]
    if len(columns) != len(header):
        raise ValueError(f"{name}: {len(columns)} columns for a {len(header)}-column schema")
    rows = list(zip(*columns, strict=True))
    with path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerows(rows)
    return len(rows)


def _blank_nan(values: np.ndarray, places: int = 4) -> list:
    return [None if np.isnan(v) else round(float(v), places) for v in values]


def forecast_eval_columns(frame: EvalFrame) -> list[list]:
    """Cell-level errors for every step at the frame's lag, stacked step by step."""
    n = len(frame)
    out: list[list] = [[] for _ in EXPORT_SCHEMAS["forecast_eval"]]
    for step in STEPS:
        prior = prior_step(step)
        error = frame.forecast[step] - frame.actual
        blank = np.full(n, np.nan)
        prior_abs = frame.abs_error(prior) if prior else blank
        naive_abs = frame.abs_error("naive") if step != "naive" else blank
        block = [
            frame.sku.tolist(),
            frame.family.tolist(),
            frame.customer.tolist(),
            frame.key_account.astype(int).tolist(),
            frame.week.tolist(),
            frame.promo.astype(int).tolist(),
            [frame.lag] * n,
            [step] * n,
            [STEP_ORDER[step]] * n,
            (frame.week - frame.lag).tolist(),
            frame.actual.tolist(),
            np.round(frame.forecast[step], 2).tolist(),
            np.round(error, 2).tolist(),
            np.round(np.abs(error), 2).tolist(),
            _blank_nan(prior_abs, 2),
            _blank_nan(naive_abs, 2),
        ]
        for column, values in zip(out, block, strict=True):
            column.extend(values)
    return out


def _scope_rows(ev: Evaluation) -> list[list]:
    rows: list[list] = []
    for scope in ev.scopes:
        ranked = sorted(scope.steps, key=lambda s: s.wmape)
        rank = {s.step: i + 1 for i, s in enumerate(ranked)}
        rows.extend(_step_rows(ev.lag, scope, rank))
    return rows


def _step_rows(lag: int, scope: Scope, rank: dict[str, int]) -> list[list]:
    def ci(x, i):
        return None if x is None else round(x[i], 6)

    return [
        [
            lag,
            scope.kind,
            scope.family,
            scope.customer,
            s.step,
            STEP_ORDER[s.step],
            round(s.wmape, 6),
            round(s.bias, 6),
            None if s.fva_prior is None else round(s.fva_prior, 6),
            ci(s.fva_prior_ci, 0),
            ci(s.fva_prior_ci, 1),
            None if s.fva_naive is None else round(s.fva_naive, 6),
            ci(s.fva_naive_ci, 0),
            ci(s.fva_naive_ci, 1),
            s.verdict,
            rank[s.step],
        ]
        for s in scope.steps
    ]


def export_all(
    store: SnapshotStore,
    out_dir: Path,
    lags: Sequence[int] = DEFAULT_EXPORT_LAGS,
    *,
    seed: int,
    block_length: int,
    resamples: int,
) -> dict[str, int]:
    """Write forecast_eval.csv, stairstep_summary.csv and override_log.csv; return row counts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for lag in lags:
        require_integrity(store, lag)

    eval_cols = [[] for _ in EXPORT_SCHEMAS["forecast_eval"]]
    summary_rows: list[list] = []
    override_cols = [[] for _ in EXPORT_SCHEMAS["override_log"]]
    for lag in lags:
        frame = store.eval_frame(lag)
        if len(frame) == 0:
            raise ValueError(f"no cells with a version at lag {lag}")
        for column, values in zip(eval_cols, forecast_eval_columns(frame), strict=True):
            column.extend(values)
        ev = evaluate_frame(frame, seed=seed, block_length=block_length, resamples=resamples)
        summary_rows.extend(_scope_rows(ev))

        log = build_override_log(frame)
        block = [
            [lag] * len(log),
            log.sku.tolist(),
            log.family.tolist(),
            log.customer.tolist(),
            log.key_account.astype(int).tolist(),
            log.week.tolist(),
            log.promo.astype(int).tolist(),
            log.planner.tolist(),
            log.sales.tolist(),
            log.consensus.tolist(),
            log.actual.tolist(),
            log.direction.tolist(),
            np.round(log.pct_change, 4).tolist(),
            log.size_class.tolist(),
            log.toward_actual.astype(int).tolist(),
            np.round(log.planner_abs_error, 2).tolist(),
            np.round(log.sales_abs_error, 2).tolist(),
        ]
        for column, values in zip(override_cols, block, strict=True):
            column.extend(values)

    counts = {
        "forecast_eval": _write(out_dir / CSV_FILES["forecast_eval"], "forecast_eval", eval_cols),
        "stairstep_summary": _write(
            out_dir / CSV_FILES["stairstep_summary"],
            "stairstep_summary",
            list(zip(*summary_rows, strict=True)),
        ),
        "override_log": _write(out_dir / CSV_FILES["override_log"], "override_log", override_cols),
    }
    return counts
