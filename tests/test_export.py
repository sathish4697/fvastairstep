"""The exported CSVs, and the workbook's formulas computed over them."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from fvastairstep.calc import evaluate_formula
from fvastairstep.domain import STEPS
from fvastairstep.exporter import export_all
from fvastairstep.integrity import IntegrityError
from fvastairstep.overrides import build_override_log, summarise
from fvastairstep.registry import CALCULATED_FIELDS, CSV_FILES, EXPORT_SCHEMAS


@pytest.fixture(scope="module")
def exported(store, tmp_path_factory):
    out = tmp_path_factory.mktemp("tableau") / "data"
    counts = export_all(store, out, (0, 2), seed=7, block_length=4, resamples=500)
    return out, counts


def read(out: Path, name: str) -> list[dict[str, str]]:
    with (out / CSV_FILES[name]).open(newline="") as fh:
        return list(csv.DictReader(fh))


def formula(caption: str) -> str:
    return next(f.formula for f in CALCULATED_FIELDS if f.caption == caption)


def test_files_exist_with_the_registry_headers(exported):
    out, _ = exported
    assert sorted(p.name for p in out.iterdir()) == sorted(CSV_FILES.values())
    for name, schema in EXPORT_SCHEMAS.items():
        with (out / CSV_FILES[name]).open(newline="") as fh:
            assert next(csv.reader(fh)) == [c for c, _ in schema]


def test_row_counts(exported, ev0, ev2, frame2, store):
    _, counts = exported
    assert counts["forecast_eval"] == 2 * 11520 * 5
    assert counts["stairstep_summary"] == 2 * 17 * 5  # 17 scopes, 5 steps, 2 lags
    expected = len(build_override_log(store.eval_frame(0))) + len(build_override_log(frame2))
    assert counts["override_log"] == expected


def test_forecast_eval_rows_are_cell_level_errors(exported, data):
    out, _ = exported
    rows = [r for r in read(out, "forecast_eval") if r["lag"] == "2"]
    row = next(
        r
        for r in rows
        if (r["sku"], r["customer"], r["target_week"], r["step"])
        == ("OAT-03", "KEY-GROCER", "70", "sales")
    )
    i = next(
        k
        for k in range(data.n_series)
        if (data.sku[k], data.customer[k]) == ("OAT-03", "KEY-GROCER")
    )
    t = list(data.target_weeks).index(70)
    assert float(row["actual"]) == data.actuals[i, 70]
    assert float(row["forecast"]) == pytest.approx(data.forecasts[2]["sales"][i, t], abs=0.006)
    assert float(row["error"]) == pytest.approx(
        float(row["forecast"]) - float(row["actual"]), abs=0.01
    )
    assert row["creation_week"] == "68"
    planner = float(
        next(
            r["forecast"]
            for r in rows
            if (r["sku"], r["customer"], r["target_week"], r["step"])
            == ("OAT-03", "KEY-GROCER", "70", "planner")
        )
    )
    assert float(row["prior_abs_error"]) == pytest.approx(
        abs(planner - float(row["actual"])), abs=0.01
    )


def test_naive_rows_have_no_prior_or_naive_comparison(exported):
    out, _ = exported
    naive = [r for r in read(out, "forecast_eval") if r["step"] == "naive"]
    assert all(r["prior_abs_error"] == "" and r["naive_abs_error"] == "" for r in naive)


def test_tableau_calculated_fields_equal_the_python_reference(exported, ev2):
    out, _ = exported
    rows = [r for r in read(out, "forecast_eval") if r["lag"] == "2"]
    by_step = {s: [r for r in rows if r["step"] == s] for s in STEPS}
    for step in STEPS:
        ref = ev2.overall.stats(step)
        got = {
            "WMAPE": evaluate_formula(formula("WMAPE"), by_step[step]),
            "Bias %": evaluate_formula(formula("Bias %"), by_step[step]),
        }
        assert got["WMAPE"] == pytest.approx(ref.wmape, abs=2e-5)
        assert got["Bias %"] == pytest.approx(ref.bias, abs=2e-5)
        if ref.fva_prior is not None:
            fva = evaluate_formula(formula("FVA vs Prior Step"), by_step[step])
            assert fva == pytest.approx(ref.fva_prior, abs=2e-5)
        if ref.fva_naive is not None:
            fva = evaluate_formula(formula("FVA vs Naive"), by_step[step])
            assert fva == pytest.approx(ref.fva_naive, abs=2e-5)


def test_tableau_calculation_for_a_segment_equals_the_segment_reference(exported, ev2):
    out, _ = exported
    rows = [
        r
        for r in read(out, "forecast_eval")
        if r["lag"] == "2"
        and r["step"] == "sales"
        and r["family"] == "oat drinks"
        and r["customer"] == "KEY-GROCER"
    ]
    ref = ev2.scope("family_customer", "oat drinks", "KEY-GROCER").stats("sales")
    assert evaluate_formula(formula("FVA vs Prior Step"), rows) == pytest.approx(
        ref.fva_prior, abs=1e-4
    )
    regular = [r for r in rows if r["promo"] == "0"]
    assert evaluate_formula(formula("Bias %"), regular) == pytest.approx(
        ref.bias_nonpromo, abs=1e-4
    )


def test_override_hit_rate_calculation_equals_the_reference(exported, frame2, ev2):
    out, _ = exported
    rows = [r for r in read(out, "override_log") if r["lag"] == "2"]
    stats = {(r.direction, r.size_class): r for r in summarise(build_override_log(frame2), ev2)}
    for direction in ("up", "down"):
        subset = [r for r in rows if r["direction"] == direction]
        got = evaluate_formula(formula("Override Hit Rate"), subset)
        assert got == pytest.approx(stats[(direction, "all")].hit_rate, abs=1e-9)
        assert len(subset) == stats[(direction, "all")].count


def test_summary_carries_the_bootstrap_intervals(exported):
    out, _ = exported
    rows = read(out, "stairstep_summary")
    row = next(r for r in rows if (r["lag"], r["scope"], r["step"]) == ("2", "overall", "sales"))
    assert float(row["fva_vs_prior_hi"]) < 0
    assert float(row["fva_vs_prior"]) < 0
    assert row["verdict"] == "harmful"
    ranks = {
        r["step"]: r["wmape_rank"] for r in rows if r["lag"] == "2" and r["scope"] == "overall"
    }
    assert ranks["planner"] == "1"
    ranks0 = {
        r["step"]: r["wmape_rank"] for r in rows if r["lag"] == "0" and r["scope"] == "overall"
    }
    assert ranks0["consensus"] == "1"
    naive = next(r for r in rows if (r["lag"], r["scope"], r["step"]) == ("2", "overall", "naive"))
    assert naive["fva_vs_prior"] == "" and naive["verdict"] == "n/a"


def test_export_refuses_a_store_that_fails_integrity(tmp_path):
    from conftest import build_fixture_store

    store = build_fixture_store([100, 120, 80, 100], {s: [100, 120, 80, 100] for s in STEPS})
    store.add_version("ALM-01", "KEY-GROCER", 12, "sales", 13, 80.0)
    with pytest.raises(IntegrityError, match="created-after-target"):
        export_all(store, tmp_path / "out", (2,), seed=1, block_length=2, resamples=50)
    assert not (tmp_path / "out" / "forecast_eval.csv").exists()
