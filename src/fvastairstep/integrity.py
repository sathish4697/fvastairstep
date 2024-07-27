"""Integrity checks that must pass before any forecast is scored.

A version created after its target week would let a late override look prescient, a second version
of the same step and lag makes a cell ambiguous, and a cell without every step cannot be compared.
Each violation names the cell.
"""

from __future__ import annotations

from dataclasses import dataclass

from .domain import STEPS
from .store import SnapshotStore


@dataclass(frozen=True)
class Violation:
    kind: str
    message: str


class IntegrityError(Exception):
    def __init__(self, violations: list[Violation], shown: int = 10):
        self.violations = violations
        lines = [f"{len(violations)} integrity violation(s):"]
        lines += [f"  [{v.kind}] {v.message}" for v in violations[:shown]]
        if len(violations) > shown:
            lines.append(f"  ... and {len(violations) - shown} more")
        super().__init__("\n".join(lines))


def _cell(sku: str, customer: str, week: int) -> str:
    return f"{sku} x {customer}, target week {week}"


def check_integrity(store: SnapshotStore, lag: int) -> list[Violation]:
    """All violations in the store that affect scoring at `lag`.

    Versions from the future and lag/creation-week mismatches are checked store-wide, because a
    corrupt snapshot is corrupt at every lag; duplicates and missing steps only at `lag`.
    """
    con = store.con
    found: list[Violation] = []

    rows = con.execute(
        """SELECT sku, customer, target_week, step, creation_week FROM snapshots
           WHERE creation_week > target_week ORDER BY sku, customer, target_week, step"""
    ).fetchall()
    for sku, customer, week, step, created in rows:
        found.append(
            Violation(
                "created-after-target",
                f"{_cell(sku, customer, week)}: {step} version created in week {created}, "
                "after its target week",
            )
        )

    rows = con.execute(
        """SELECT sku, customer, target_week, step, creation_week, lag FROM snapshots
           WHERE lag <> target_week - creation_week AND creation_week <= target_week
           ORDER BY sku, customer, target_week, step"""
    ).fetchall()
    for sku, customer, week, step, created, stored in rows:
        found.append(
            Violation(
                "lag-mismatch",
                f"{_cell(sku, customer, week)}: {step} version has lag {stored} but was created "
                f"in week {created}",
            )
        )

    rows = con.execute(
        """SELECT sku, customer, target_week, step, count(*) FROM snapshots WHERE lag = ?
           GROUP BY sku, customer, target_week, step HAVING count(*) > 1
           ORDER BY sku, customer, target_week, step""",
        [lag],
    ).fetchall()
    for sku, customer, week, step, n in rows:
        found.append(
            Violation(
                "duplicate-version",
                f"{_cell(sku, customer, week)}: {n} {step} versions at lag {lag}",
            )
        )

    step_values = ", ".join(f"('{s}')" for s in STEPS)
    rows = con.execute(
        f"""
        WITH cells AS (
            SELECT DISTINCT v.sku, v.customer, v.target_week FROM snapshots v
            JOIN actuals a USING (sku, customer, target_week) WHERE v.lag = ?
        )
        SELECT c.sku, c.customer, c.target_week, s.step FROM cells c
        CROSS JOIN (VALUES {step_values}) AS s(step)
        WHERE NOT EXISTS (
            SELECT 1 FROM snapshots v
            WHERE v.sku = c.sku AND v.customer = c.customer AND v.target_week = c.target_week
              AND v.lag = ? AND v.step = s.step AND v.value IS NOT NULL AND NOT isnan(v.value)
        )
        ORDER BY c.sku, c.customer, c.target_week, s.step
        """,
        [lag, lag],
    ).fetchall()
    for sku, customer, week, step in rows:
        found.append(
            Violation("missing-step", f"{_cell(sku, customer, week)}: missing {step} at lag {lag}")
        )
    return found


def require_integrity(store: SnapshotStore, lag: int) -> None:
    """Raise `IntegrityError` when any check fails."""
    violations = check_integrity(store, lag)
    if violations:
        raise IntegrityError(violations)
