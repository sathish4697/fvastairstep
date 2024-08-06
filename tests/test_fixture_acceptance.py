"""The hand-computed fixture from the specification, and the integrity checks."""

from __future__ import annotations

import pytest
from conftest import build_fixture_store

from fvastairstep.evaluate import bias, evaluate, verdict, wmape
from fvastairstep.integrity import IntegrityError, check_integrity

ACTUAL = [100, 120, 80, 100]
NAIVE = [90, 110, 100, 100]
STATISTICAL = [95, 125, 85, 100]
SALES = [110, 130, 90, 110]
STEPS = {
    "naive": NAIVE,
    "statistical": STATISTICAL,
    "planner": STATISTICAL,
    "sales": SALES,
    "consensus": SALES,
}


@pytest.fixture
def fixture_store():
    store = build_fixture_store(ACTUAL, STEPS)
    yield store
    store.close()


def test_wmape_and_bias_by_hand():
    import numpy as np

    a = np.array(ACTUAL, dtype=float)
    assert wmape(a, np.array(NAIVE, dtype=float)) == pytest.approx(0.10)
    assert wmape(a, np.array(STATISTICAL, dtype=float)) == pytest.approx(0.0375)
    assert wmape(a, np.array(SALES, dtype=float)) == pytest.approx(0.10)
    assert bias(a, np.array(SALES, dtype=float)) == pytest.approx(0.10)
    assert bias(a, np.array(NAIVE, dtype=float)) == pytest.approx(0.0)
    assert bias(a, np.array(STATISTICAL, dtype=float)) == pytest.approx(0.0125)


def test_fixture_scores_through_the_store(fixture_store):
    ev = evaluate(fixture_store, 2, resamples=200)
    stats = {s.step: s for s in ev.overall.steps}
    assert stats["naive"].wmape == pytest.approx(0.10)
    assert stats["statistical"].wmape == pytest.approx(0.0375)
    assert stats["sales"].wmape == pytest.approx(0.10)
    assert stats["sales"].bias == pytest.approx(0.10)
    assert stats["statistical"].fva_prior == pytest.approx(0.0625)  # +6.25 pp vs naive
    assert stats["statistical"].fva_naive == pytest.approx(0.0625)
    assert stats["sales"].fva_prior == pytest.approx(-0.0625)  # -6.25 pp vs statistical
    assert stats["planner"].fva_prior == pytest.approx(0.0)


def test_verdict_calls_harm_only_when_the_interval_excludes_zero():
    assert verdict((0.01, 0.05)) == "adds value"
    assert verdict((-0.05, -0.01)) == "harmful"
    assert verdict((-0.02, 0.03)) == "not distinguishable from zero"
    assert verdict(None) == "n/a"


def test_clean_store_has_no_violations(fixture_store):
    assert check_integrity(fixture_store, 2) == []


def test_version_created_after_its_target_week_fails_naming_the_cell(fixture_store):
    # Target week 12, created in week 13: a late override that "predicts" week 12.
    fixture_store.add_version("ALM-01", "KEY-GROCER", 12, "sales", 13, 80.0)
    violations = check_integrity(fixture_store, 2)
    assert [v.kind for v in violations] == ["created-after-target"]
    assert "ALM-01 x KEY-GROCER, target week 12" in violations[0].message
    with pytest.raises(IntegrityError, match=r"ALM-01 x KEY-GROCER, target week 12"):
        evaluate(fixture_store, 2, resamples=50)


def test_duplicate_step_and_lag_for_one_cell_fails(fixture_store):
    fixture_store.add_version("ALM-01", "KEY-GROCER", 11, "planner", 9, 126.0)
    violations = check_integrity(fixture_store, 2)
    assert [v.kind for v in violations] == ["duplicate-version"]
    assert (
        "target week 11" in violations[0].message and "2 planner versions" in violations[0].message
    )
    with pytest.raises(IntegrityError, match="duplicate-version"):
        evaluate(fixture_store, 2, resamples=50)


def test_duplicate_at_another_lag_does_not_block_this_lag(fixture_store):
    fixture_store.add_version("ALM-01", "KEY-GROCER", 11, "planner", 7, 126.0)  # lag 4, once
    fixture_store.add_version("ALM-01", "KEY-GROCER", 11, "planner", 7, 127.0)  # lag 4, twice
    assert check_integrity(fixture_store, 2) == []
    assert "duplicate-version" in [v.kind for v in check_integrity(fixture_store, 4)]


def test_missing_consensus_for_an_evaluated_cell_fails():
    steps = {k: v for k, v in STEPS.items() if k != "consensus"}
    store = build_fixture_store(ACTUAL, steps)
    violations = check_integrity(store, 2)
    assert len(violations) == 4  # one per week
    assert all(v.kind == "missing-step" and "missing consensus" in v.message for v in violations)
    with pytest.raises(IntegrityError, match="missing consensus"):
        evaluate(store, 2, resamples=50)
    store.close()


def test_lag_that_disagrees_with_creation_week_is_flagged(fixture_store):
    fixture_store.con.execute(
        "UPDATE snapshots SET lag = 3 WHERE step = 'sales' AND target_week = 10"
    )
    violations = check_integrity(fixture_store, 2)
    assert "lag-mismatch" in [v.kind for v in violations]
    mismatch = next(v for v in violations if v.kind == "lag-mismatch")
    assert "has lag 3 but was created in week 8" in mismatch.message
