"""Static validation of the Tableau workbook."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from fvastairstep.registry import (
    CALC_CAPTIONS,
    CALCULATED_FIELDS,
    DASHBOARD,
    EXPORT_SCHEMAS,
    WORKSHEETS,
)
from fvastairstep.twb import workbook_xml, write_twb
from fvastairstep.twb_validate import validate_twb

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture
def twb(tmp_path) -> Path:
    return write_twb(tmp_path / "tableau" / "fvastairstep.twb")


def edit(path: Path, old: str, new: str, count: int = -1) -> None:
    text = path.read_text()
    assert old in text, f"{old!r} not in workbook"
    path.write_text(text.replace(old, new, count))


def test_generated_workbook_is_valid(twb):
    assert validate_twb(twb) == []


def test_committed_workbook_is_the_generated_one_and_is_valid():
    committed = REPO / "tableau" / "fvastairstep.twb"
    assert committed.read_text() == workbook_xml()
    assert validate_twb(committed) == []


def test_one_textscan_datasource_per_csv_with_a_relative_directory():
    root = ET.fromstring(workbook_xml())
    conns = root.findall("./datasources/datasource//connection[@class='textscan']")
    assert sorted(c.get("filename") for c in conns) == [
        "forecast_eval.csv",
        "override_log.csv",
        "stairstep_summary.csv",
    ]
    assert {c.get("directory") for c in conns} == {"data"}


def test_calculated_field_captions_equal_the_registry():
    root = ET.fromstring(workbook_xml())
    top = [
        c.get("caption")
        for c in root.findall("./datasources/datasource/column")
        if c.find("calculation") is not None
    ]
    assert sorted(top) == sorted(CALC_CAPTIONS)
    assert CALC_CAPTIONS == (
        "WMAPE",
        "Bias %",
        "FVA vs Prior Step",
        "FVA vs Naive",
        "Override Hit Rate",
    )
    formulas = {
        c.get("caption"): c.find("calculation").get("formula")
        for c in root.findall("./datasources/datasource/column")
        if c.find("calculation") is not None
    }
    assert formulas == {f.caption: f.formula for f in CALCULATED_FIELDS}


def test_worksheets_and_one_dashboard_over_them():
    root = ET.fromstring(workbook_xml())
    assert [w.get("name") for w in root.findall("./worksheets/worksheet")] == list(WORKSHEETS)
    dashboards = root.findall("./dashboards/dashboard")
    assert [d.get("name") for d in dashboards] == [DASHBOARD]
    zones = [z.get("name") for z in dashboards[0].iter("zone") if z.get("name")]
    assert sorted(zones) == sorted(WORKSHEETS)


def test_each_worksheet_filters_to_one_lag_or_scope_so_aggregates_are_not_mixed():
    root = ET.fromstring(workbook_xml())
    members = {}
    for sheet in root.findall("./worksheets/worksheet"):
        members[sheet.get("name")] = [
            f.find("groupfilter").get("member") for f in sheet.findall("./table/view/filter")
        ]
    assert members == {
        "Stairstep": ["2", '"overall"'],
        "FVA by Family": ["2"],
        "Override Direction": ["2"],
        "Lag Sensitivity": ['"overall"'],
    }


def test_step_axis_is_sorted_by_step_order_not_alphabetically():
    root = ET.fromstring(workbook_xml())
    for name in ("Stairstep", "FVA by Family"):
        sheet = next(w for w in root.findall("./worksheets/worksheet") if w.get("name") == name)
        (sort,) = sheet.findall("./table/view/computed-sort")
        assert sort.get("column").endswith("[none:step:nk]")
        assert sort.get("using").endswith("[min:step_order:qk]")
        assert sort.get("direction") == "ASC"


def test_stairstep_sheet_shows_the_interval_and_the_verdict():
    root = ET.fromstring(workbook_xml())
    sheet = next(w for w in root.findall("./worksheets/worksheet") if w.get("name") == "Stairstep")
    shown = {ci.get("column") for ci in sheet.iter("column-instance")}
    assert {"[fva_vs_prior]", "[fva_vs_prior_lo]", "[fva_vs_prior_hi]", "[verdict]"} <= shown
    rows = sheet.find("./table/rows").text
    assert all(m in rows for m in ("fva_vs_prior:", "fva_vs_prior_lo", "fva_vs_prior_hi"))
    assert len(sheet.findall("./table/panes/pane")) == 3


def test_removing_the_sort_from_the_stairstep_sheet_fails(twb):
    text = twb.read_text()
    start = text.index("<computed-sort")
    end = text.index("/>", start) + 2
    twb.write_text(text[:start] + text[end:], encoding="utf-8")
    problems = validate_twb(twb)
    assert any(
        "worksheet 'Stairstep': axis 'step' has no sort" in p and "'step_order'" in p
        for p in problems
    )


def test_sorting_the_step_axis_by_anything_else_fails(twb):
    edit(twb, '[min:step_order:qk]" />', '[sum:bias:qk]" />', 1)
    problems = validate_twb(twb)
    assert any("is sorted by" in p and "not 'step_order'" in p for p in problems)


def test_a_stairstep_sheet_without_the_interval_fails(twb):
    text = twb.read_text()
    sheet_start = text.index('<worksheet name="Stairstep">')
    sheet_end = text.index("</worksheet>", sheet_start)
    sheet = text[sheet_start:sheet_end]
    sheet = sheet.replace("fva_vs_prior_lo", "fva_vs_prior").replace(
        "fva_vs_prior_hi", "fva_vs_prior"
    )
    twb.write_text(text[:sheet_start] + sheet + text[sheet_end:], encoding="utf-8")
    problems = validate_twb(twb)
    assert "worksheet 'Stairstep' does not show [fva_vs_prior_lo]" in problems
    assert "worksheet 'Stairstep' does not show [fva_vs_prior_hi]" in problems


def test_committed_small_extracts_open_with_the_workbook():
    data = REPO / "tableau" / "data"
    assert (data / "stairstep_summary.csv").is_file() and (data / "override_log.csv").is_file()
    assert validate_twb(REPO / "tableau" / "fvastairstep.twb", data) == []


def test_committed_extracts_match_a_fresh_export_with_default_settings(store, tmp_path):
    from fvastairstep.domain import BOOTSTRAP_BLOCK, BOOTSTRAP_RESAMPLES, DEFAULT_SEED
    from fvastairstep.exporter import DEFAULT_EXPORT_LAGS, export_all

    export_all(
        store,
        tmp_path,
        DEFAULT_EXPORT_LAGS,
        seed=DEFAULT_SEED,
        block_length=BOOTSTRAP_BLOCK,
        resamples=BOOTSTRAP_RESAMPLES,
    )
    for name in ("stairstep_summary.csv", "override_log.csv"):
        committed = (REPO / "tableau" / "data" / name).read_text()
        assert committed == (tmp_path / name).read_text(), f"{name} is stale; run `export`"


def test_a_calculation_referencing_a_missing_column_fails_with_a_precise_message(twb):
    edit(twb, "SUM([abs_error]) / SUM([actual])", "SUM([abs_err]) / SUM([actual])")
    problems = validate_twb(twb)
    assert (
        "data source 'forecast_eval': calculated field 'WMAPE' references [abs_err], which is "
        "not a column of forecast_eval.csv or a calculated field"
    ) in problems


def test_a_caption_that_differs_from_the_registry_fails(twb):
    edit(twb, 'caption="Bias %"', 'caption="Bias Pct"')
    problems = validate_twb(twb)
    assert any("calculated field caption 'Bias Pct' is not in the registry" in p for p in problems)
    assert any("registry calculated field 'Bias %' is missing" in p for p in problems)


def test_an_absolute_data_directory_fails(twb):
    edit(twb, 'directory="data"', 'directory="/srv/dashboards/data"')
    problems = validate_twb(twb)
    assert any("absolute path" in p and "/srv/dashboards/data" in p for p in problems)


def test_a_windows_drive_path_and_a_parent_escape_fail(twb):
    edit(twb, 'directory="data"', 'directory="C:\\\\extracts"', count=1)
    assert any("absolute path" in p for p in validate_twb(twb))
    edit(twb, 'directory="C:\\\\extracts"', 'directory="../../data"')
    assert any("leaves the workbook folder" in p for p in validate_twb(twb))


def test_a_sheet_using_a_missing_column_fails(twb):
    edit(twb, "[none:step:nk]", "[none:stepp:nk]")
    problems = validate_twb(twb)
    assert any("worksheet 'Stairstep'" in p and "stepp" in p for p in problems)


def test_a_dashboard_zone_for_a_missing_sheet_fails(twb):
    edit(twb, 'name="Lag Sensitivity" w=', 'name="Lag Sensitivty" w=')
    problems = validate_twb(twb)
    assert any("places worksheet 'Lag Sensitivty'" in p for p in problems)


def test_header_of_a_real_csv_takes_precedence_over_the_registry(twb, tmp_path):
    data = tmp_path / "tableau" / "data"
    data.mkdir()
    header = ",".join(c for c, _ in EXPORT_SCHEMAS["forecast_eval"] if c != "abs_error")
    (data / "forecast_eval.csv").write_text(header + "\n")
    problems = validate_twb(twb, data)
    assert any("references [abs_error]" in p for p in problems)
    assert any("declares column 'abs_error'" in p for p in problems)


def test_malformed_xml_is_reported(tmp_path):
    bad = tmp_path / "bad.twb"
    bad.write_text("<workbook><datasources></workbook>")
    assert validate_twb(bad)[0].startswith("cannot read workbook")
