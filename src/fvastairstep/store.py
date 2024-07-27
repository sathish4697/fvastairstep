"""DuckDB snapshot store: actuals plus every version of every forecast.

`snapshots` holds one row per (SKU, customer, target week, step, version). `lag` is stored next to
`creation_week` (lag = target week - creation week) so a corrupt row is visible to the integrity
checks instead of being silently recomputed. There are deliberately no key constraints: the checks
in `integrity.py` are what refuses a duplicate or a version from the future.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np

from .domain import STEPS
from .synth import SyntheticData

SCHEMA = """
CREATE TABLE actuals (
    sku VARCHAR, family VARCHAR, customer VARCHAR, key_account BOOLEAN,
    target_week INTEGER, actual DOUBLE, promo BOOLEAN
);
CREATE TABLE snapshots (
    sku VARCHAR, customer VARCHAR, target_week INTEGER, step VARCHAR,
    creation_week INTEGER, lag INTEGER, value DOUBLE
);
"""


@dataclass(frozen=True)
class EvalFrame:
    """Cells with an actual and a version at one lag, one row per cell, sorted by cell."""

    lag: int
    sku: np.ndarray
    family: np.ndarray
    customer: np.ndarray
    key_account: np.ndarray
    week: np.ndarray
    promo: np.ndarray
    actual: np.ndarray
    forecast: dict[str, np.ndarray]

    def __len__(self) -> int:
        return len(self.week)

    def abs_error(self, step: str) -> np.ndarray:
        return np.abs(self.forecast[step] - self.actual)


class SnapshotStore:
    def __init__(self, path: str | Path = ":memory:", *, read_only: bool = False):
        self.path = str(path)
        self.con = duckdb.connect(self.path, read_only=read_only)

    def __enter__(self) -> SnapshotStore:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self.con.close()

    def create_schema(self) -> None:
        self.con.execute(SCHEMA)

    def _insert(self, table: str, columns: dict[str, np.ndarray]) -> None:
        self.con.register("incoming", columns)
        try:
            self.con.execute(f"INSERT INTO {table} SELECT * FROM incoming")
        finally:
            self.con.unregister("incoming")

    def add_actuals(
        self,
        sku: np.ndarray,
        family: np.ndarray,
        customer: np.ndarray,
        key_account: np.ndarray,
        actuals: np.ndarray,
        promo: np.ndarray,
    ) -> None:
        """Insert a (n_series, n_weeks) actuals matrix, one row per series and week."""
        n_series, n_weeks = actuals.shape
        self._insert(
            "actuals",
            {
                "sku": np.repeat(sku, n_weeks),
                "family": np.repeat(family, n_weeks),
                "customer": np.repeat(customer, n_weeks),
                "key_account": np.repeat(key_account, n_weeks),
                "target_week": np.tile(np.arange(n_weeks, dtype=np.int32), n_series),
                "actual": actuals.reshape(-1),
                "promo": promo.reshape(-1),
            },
        )

    def add_versions(
        self,
        sku: np.ndarray,
        customer: np.ndarray,
        target_weeks: np.ndarray,
        step: str,
        lag: int,
        values: np.ndarray,
    ) -> None:
        """Insert one step at one lag for a (n_series, n_targets) matrix of values."""
        n_series, n_targets = values.shape
        target = np.tile(target_weeks.astype(np.int32), n_series)
        self._insert(
            "snapshots",
            {
                "sku": np.repeat(sku, n_targets),
                "customer": np.repeat(customer, n_targets),
                "target_week": target,
                "step": np.full(target.shape, step),
                "creation_week": target - np.int32(lag),
                "lag": np.full(target.shape, lag, dtype=np.int32),
                "value": values.reshape(-1),
            },
        )

    def add_version(
        self, sku: str, customer: str, target_week: int, step: str, creation_week: int, value: float
    ) -> None:
        """Insert a single version; lag is derived as target week - creation week."""
        self.con.execute(
            "INSERT INTO snapshots VALUES (?, ?, ?, ?, ?, ?, ?)",
            [sku, customer, target_week, step, creation_week, target_week - creation_week, value],
        )

    @classmethod
    def from_synthetic(cls, data: SyntheticData, path: str | Path = ":memory:") -> SnapshotStore:
        store = cls(path)
        store.create_schema()
        store.add_actuals(
            data.sku, data.family, data.customer, data.key_account, data.actuals, data.promo
        )
        for lag, by_step in data.forecasts.items():
            for step, values in by_step.items():
                store.add_versions(data.sku, data.customer, data.target_weeks, step, lag, values)
        return store

    def lags_present(self) -> list[int]:
        rows = self.con.execute("SELECT DISTINCT lag FROM snapshots ORDER BY lag").fetchall()
        return [int(r[0]) for r in rows]

    def eval_frame(self, lag: int) -> EvalFrame:
        """Pivot the versions at `lag` next to the actual, one row per evaluated cell."""
        pivots = ", ".join(
            f"max(v.value) FILTER (WHERE v.step = '{step}') AS {step}" for step in STEPS
        )
        cols = self.con.execute(
            f"""
            SELECT a.sku, a.family, a.customer, a.key_account, a.target_week AS week, a.promo,
                   a.actual, {pivots}
            FROM actuals a
            JOIN snapshots v
              ON v.sku = a.sku AND v.customer = a.customer AND v.target_week = a.target_week
            WHERE v.lag = ?
            GROUP BY a.sku, a.family, a.customer, a.key_account, a.target_week, a.promo, a.actual
            ORDER BY a.sku, a.customer, a.target_week
            """,
            [lag],
        ).fetchnumpy()
        return EvalFrame(
            lag=lag,
            sku=cols["sku"],
            family=cols["family"],
            customer=cols["customer"],
            key_account=np.asarray(cols["key_account"], dtype=bool),
            week=np.asarray(cols["week"], dtype=int),
            promo=np.asarray(cols["promo"], dtype=bool),
            actual=np.asarray(cols["actual"], dtype=float),
            forecast={step: np.asarray(cols[step], dtype=float) for step in STEPS},
        )
