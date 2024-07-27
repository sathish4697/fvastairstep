"""What the Tableau workbook must contain: extract schemas, calculated fields, sheet names.

The exporter writes these columns, the workbook builder declares them, and the validator checks the
workbook against them, so a rename in one place breaks the tests instead of the dashboard.
"""

from __future__ import annotations

from dataclasses import dataclass

# (column, Tableau datatype). Flags are written as 1/0 so the text scan reads them as numbers.
EXPORT_SCHEMAS: dict[str, tuple[tuple[str, str], ...]] = {
    "forecast_eval": (
        ("sku", "string"),
        ("family", "string"),
        ("customer", "string"),
        ("key_account", "integer"),
        ("target_week", "integer"),
        ("promo", "integer"),
        ("lag", "integer"),
        ("step", "string"),
        ("step_order", "integer"),
        ("creation_week", "integer"),
        ("actual", "real"),
        ("forecast", "real"),
        ("error", "real"),
        ("abs_error", "real"),
        ("prior_abs_error", "real"),
        ("naive_abs_error", "real"),
    ),
    "stairstep_summary": (
        ("lag", "integer"),
        ("scope", "string"),
        ("family", "string"),
        ("customer", "string"),
        ("step", "string"),
        ("step_order", "integer"),
        ("wmape", "real"),
        ("bias", "real"),
        ("fva_vs_prior", "real"),
        ("fva_vs_prior_lo", "real"),
        ("fva_vs_prior_hi", "real"),
        ("fva_vs_naive", "real"),
        ("fva_vs_naive_lo", "real"),
        ("fva_vs_naive_hi", "real"),
        ("verdict", "string"),
        ("wmape_rank", "integer"),
    ),
    "override_log": (
        ("lag", "integer"),
        ("sku", "string"),
        ("family", "string"),
        ("customer", "string"),
        ("key_account", "integer"),
        ("target_week", "integer"),
        ("promo", "integer"),
        ("planner", "real"),
        ("sales", "real"),
        ("consensus", "real"),
        ("actual", "real"),
        ("direction", "string"),
        ("pct_change", "real"),
        ("size_class", "string"),
        ("moved_toward_actual", "integer"),
        ("planner_abs_error", "real"),
        ("sales_abs_error", "real"),
    ),
}

CSV_FILES = {name: f"{name}.csv" for name in EXPORT_SCHEMAS}


@dataclass(frozen=True)
class CalcField:
    caption: str
    datasource: str
    formula: str
    number_format: str = "p0.00%"


# Tableau aggregates are sums over the rows in view, so each equals the Python reference ratio.
CALCULATED_FIELDS: tuple[CalcField, ...] = (
    CalcField("WMAPE", "forecast_eval", "SUM([abs_error]) / SUM([actual])"),
    CalcField("Bias %", "forecast_eval", "SUM([error]) / SUM([actual])"),
    CalcField(
        "FVA vs Prior Step",
        "forecast_eval",
        "(SUM([prior_abs_error]) - SUM([abs_error])) / SUM([actual])",
    ),
    CalcField(
        "FVA vs Naive",
        "forecast_eval",
        "(SUM([naive_abs_error]) - SUM([abs_error])) / SUM([actual])",
    ),
    CalcField(
        "Override Hit Rate",
        "override_log",
        "SUM([moved_toward_actual]) / COUNT([moved_toward_actual])",
    ),
)
CALC_CAPTIONS = tuple(c.caption for c in CALCULATED_FIELDS)

WORKSHEETS = ("Stairstep", "FVA by Family", "Override Direction", "Lag Sensitivity")
DASHBOARD = "Forecast Value Added"

# What a sheet must do for the dashboard to be read correctly. `sorted`: the dimension must be on a
# shelf and ordered by the named column (Tableau sorts text alphabetically, which would shuffle the
# steps). `uses`: columns the sheet must show, so bootstrap intervals and verdicts are visible.
SHEET_RULES: dict[str, dict] = {
    "Stairstep": {
        "sorted": ("step", "step_order"),
        "uses": ("fva_vs_prior", "fva_vs_prior_lo", "fva_vs_prior_hi", "verdict"),
    },
    "FVA by Family": {"sorted": ("step", "step_order"), "uses": ()},
}
