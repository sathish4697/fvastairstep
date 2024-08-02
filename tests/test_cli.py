from __future__ import annotations

import json
import shutil

import pytest
from _cli import output_lines, plain
from typer.testing import CliRunner

from fvastairstep.cli import app
from fvastairstep.store import SnapshotStore

runner = CliRunner()


def run(*args: str):
    return runner.invoke(app, list(args))


def test_generate_writes_the_store_and_truth(tmp_path):
    result = run("generate", "--seed", "3", "--out", str(tmp_path / "d"))
    assert result.exit_code == 0, result.output
    assert "120 series, 104 weeks of actuals, 288,000 versions" in plain(result)
    truth = json.loads((tmp_path / "d" / "truth.json").read_text())
    assert truth["seed"] == 3 and truth["series"] == 120
    with SnapshotStore(tmp_path / "d" / "fvastairstep.duckdb", read_only=True) as store:
        assert store.lags_present() == [0, 1, 2, 3, 4]


def test_evaluate_prints_the_stairstep_and_segments(db_path):
    result = run("evaluate", "--lag", "2", "--db", db_path)
    assert result.exit_code == 0, result.output
    assert "FVA vs prior step (pp) [95% CI]" in plain(result)
    lines = {line.split()[0]: line for line in output_lines(result) if line.strip()}
    assert "harmful" in lines["sales"] and "adds value" in lines["planner"]
    assert "oat drinks" in plain(result) and "KEY-GROCER" in plain(result)


def test_evaluate_is_deterministic_for_a_seed(db_path):
    a = run("evaluate", "--db", db_path, "--seed", "5", "--resamples", "300")
    b = run("evaluate", "--db", db_path, "--seed", "5", "--resamples", "300")
    c = run("evaluate", "--db", db_path, "--seed", "6", "--resamples", "300")
    assert a.output == b.output
    assert plain(a) != plain(c)


def test_evaluate_fails_on_a_planted_late_version_and_names_the_cell(db_path, tmp_path):
    bad = tmp_path / "bad.duckdb"
    shutil.copy(db_path, bad)
    with SnapshotStore(bad) as store:
        store.add_version("OAT-03", "KEY-GROCER", 70, "sales", 71, 1.0)
    result = run("evaluate", "--db", str(bad))
    assert result.exit_code == 1
    assert "OAT-03 x KEY-GROCER, target week 70" in plain(result)
    assert "created-after-target" in plain(result)


def test_evaluate_fails_on_a_duplicate_version(db_path, tmp_path):
    bad = tmp_path / "dup.duckdb"
    shutil.copy(db_path, bad)
    with SnapshotStore(bad) as store:
        store.add_version("MLK-01", "REGIONAL-A", 30, "planner", 28, 500.0)
    result = run("evaluate", "--db", str(bad), "--lag", "2")
    assert result.exit_code == 1
    assert "2 planner versions at lag 2" in plain(result)
    # The same duplicate does not matter when scoring another lag.
    assert run("evaluate", "--db", str(bad), "--lag", "3", "--resamples", "100").exit_code == 0


def test_stairstep_compare_lags_reports_the_reversal(db_path):
    result = run("stairstep", "--compare-lags", "0", "2", "--db", db_path)
    assert result.exit_code == 0, result.output
    assert "Ranking reversals between lag 0 and lag 2" in plain(result)
    assert "lag 0: consensus beats planner" in plain(result)
    assert "lag 2: planner beats consensus" in plain(result)


def test_stairstep_single_lag(db_path):
    result = run("stairstep", "--lag", "2", "--db", db_path)
    assert result.exit_code == 0
    assert "consensus" in plain(result) and "Ranking reversals" not in plain(result)


def test_overrides_command(db_path):
    result = run("overrides", "--db", db_path)
    assert result.exit_code == 0, result.output
    assert "hit rate [95% CI]" in plain(result)
    rows = {tuple(line.split()[:2]): line for line in output_lines(result)[3:] if line}
    assert "damages" in rows[("up", "all")]


def test_export_then_validate_twb(db_path, tmp_path):
    out = tmp_path / "tableau" / "data"
    result = run("export", "--db", db_path, "--out", str(out), "--lags", "2", "--resamples", "200")
    assert result.exit_code == 0, result.output
    assert "forecast_eval.csv: 57,600 rows" in plain(result)
    from fvastairstep.twb import write_twb

    twb = write_twb(tmp_path / "tableau" / "fvastairstep.twb")
    ok = run("validate-twb", str(twb), "--data-dir", str(out))
    assert ok.exit_code == 0, ok.output
    assert "valid" in plain(ok)


def test_export_rejects_bad_lags(db_path, tmp_path):
    result = run("export", "--db", db_path, "--out", str(tmp_path), "--lags", "two")
    assert result.exit_code == 1 and "comma-separated integers" in plain(result)


def test_validate_twb_exits_1_and_prints_each_problem(tmp_path):
    from fvastairstep.twb import write_twb

    path = write_twb(tmp_path / "w.twb")
    path.write_text(path.read_text().replace("[actual]", "[actuals]"))
    result = run("validate-twb", str(path), "--data-dir", str(tmp_path / "none"))
    assert result.exit_code == 1
    assert "references [actuals]" in plain(result)


def test_missing_store_is_a_clear_error(tmp_path):
    result = run("evaluate", "--db", str(tmp_path / "nope.duckdb"))
    assert result.exit_code == 2
    assert "run `fvastairstep generate` first" in plain(result)


def test_report_writes_all_sections(db_path, tmp_path):
    out = tmp_path / "report.md"
    result = run("report", "--db", db_path, "--out", str(out), "--resamples", "300")
    assert result.exit_code == 0, result.output
    text = out.read_text()
    for heading in (
        "## Stairstep at lag 2 (frozen horizon)",
        "## Lag 0 versus lag 2",
        "## Sales overrides at lag 2",
        "## Family x customer at lag 2",
    ):
        assert heading in text
    assert "Integrity checks passed" in text


def test_no_arguments_shows_help():
    result = runner.invoke(app, [])
    assert "generate" in plain(result) and "validate-twb" in plain(result)


@pytest.mark.parametrize("command", ["evaluate", "stairstep", "overrides", "export", "report"])
def test_commands_accept_bootstrap_options(command):
    result = run(command, "--help")
    assert "--seed" in plain(result) and "--block-length" in plain(result)
