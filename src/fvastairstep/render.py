"""Plain-text tables for the CLI and the report."""

from __future__ import annotations

from collections.abc import Sequence

from .evaluate import Evaluation, Interval, Scope
from .lags import LagComparison
from .overrides import OverrideStats

CELL_SEP = "  "


def table(headers: Sequence[str], rows: Sequence[Sequence[str]], left: int = 1) -> str:
    """Fixed-width table; the first `left` columns are left-aligned, the rest right-aligned."""
    widths = [max(len(str(r[i])) for r in [headers, *rows]) for i in range(len(headers))]

    def fmt(row: Sequence[str]) -> str:
        cells = [
            str(v).ljust(widths[i]) if i < left else str(v).rjust(widths[i])
            for i, v in enumerate(row)
        ]
        return CELL_SEP.join(cells).rstrip()

    rule = CELL_SEP.join("-" * w for w in widths)
    return "\n".join([fmt(headers), rule, *(fmt(r) for r in rows)])


def pct(x: float | None, places: int = 2) -> str:
    return "n/a" if x is None else f"{x * 100:.{places}f}%"


def signed_pct(x: float | None, places: int = 2) -> str:
    return "n/a" if x is None else f"{x * 100:+.{places}f}%"


def pp(x: float | None, ci: Interval | None = None, places: int = 2) -> str:
    """WMAPE points, with the 95% interval when one is given."""
    if x is None:
        return "n/a"
    text = f"{x * 100:+.{places}f}"
    if ci is not None:
        text += f" [{ci[0] * 100:+.{places}f}, {ci[1] * 100:+.{places}f}]"
    return text


def stairstep_table(ev: Evaluation, scope: Scope | None = None) -> str:
    scope = scope or ev.overall
    rows = [
        [
            s.step,
            pct(s.wmape),
            signed_pct(s.bias),
            pp(s.fva_prior, s.fva_prior_ci),
            pp(s.fva_naive),
            s.verdict,
        ]
        for s in scope.steps
    ]
    return table(
        [
            "step",
            "WMAPE",
            "bias",
            "FVA vs prior step (pp) [95% CI]",
            "FVA vs naive (pp)",
            "verdict",
        ],
        rows,
    )


def segment_table(ev: Evaluation) -> str:
    rows = []
    for scope in ev.of_kind("family_customer"):
        sales = scope.stats("sales")
        rows.append(
            [
                scope.family,
                scope.customer,
                *(pct(scope.stats(step).wmape) for step in ("naive", "statistical", "planner")),
                pct(sales.wmape),
                signed_pct(sales.bias_nonpromo),
                pp(sales.fva_prior, sales.fva_prior_ci),
            ]
        )
    return table(
        [
            "family",
            "customer",
            "naive",
            "statistical",
            "planner",
            "sales",
            "sales bias, non-promo",
            "sales vs planner (pp) [95% CI]",
        ],
        rows,
        left=2,
    )


def lag_table(cmp: LagComparison) -> str:
    a, b = cmp.lags
    rows = []
    for step in cmp.ranks[a]:
        rows.append(
            [
                step,
                pct(cmp.evaluations[a].overall.stats(step).wmape),
                str(cmp.ranks[a][step]),
                pct(cmp.evaluations[b].overall.stats(step).wmape),
                str(cmp.ranks[b][step]),
            ]
        )
    rows.sort(key=lambda r: int(r[2]))
    return table(
        ["step", f"WMAPE lag {a}", f"rank lag {a}", f"WMAPE lag {b}", f"rank lag {b}"], rows
    )


def _oriented(first: str, second: str, gap) -> str:
    """'X more accurate than Y by N pp [lo, hi]', oriented so N is positive."""
    if gap.gap > 0:
        winner, loser, lo, hi = first, second, gap.ci[0], gap.ci[1]
    else:
        winner, loser, lo, hi = second, first, -gap.ci[1], -gap.ci[0]
    return (
        f"{winner} beats {loser} by {abs(gap.gap) * 100:.2f} pp [{lo * 100:+.2f}, {hi * 100:+.2f}]"
    )


def reversal_lines(cmp: LagComparison) -> list[str]:
    a, b = cmp.lags
    if not cmp.reversals:
        return [f"No ranking reversal between lag {a} and lag {b}."]
    lines = [f"Ranking reversals between lag {a} and lag {b} (WMAPE gap, 95% CI):"]
    for r in cmp.reversals:
        lines.append(f"  lag {a}: {_oriented(r.first, r.second, r.early)}")
        lines.append(f"  lag {b}: {_oriented(r.first, r.second, r.late)}")
    return lines


def override_table(rows: Sequence[OverrideStats]) -> str:
    body = [
        [
            r.direction,
            r.size_class,
            str(r.count),
            f"{pct(r.hit_rate, 1)} [{r.hit_rate_ci[0] * 100:.1f}, {r.hit_rate_ci[1] * 100:.1f}]",
            pp(r.fva, r.fva_ci),
            r.verdict,
        ]
        for r in rows
    ]
    return table(
        [
            "direction",
            "size",
            "overrides",
            "hit rate [95% CI]",
            "FVA on overridden cells (pp) [95% CI]",
            "verdict",
        ],
        body,
        left=2,
    )
