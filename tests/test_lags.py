from __future__ import annotations

import pytest

from fvastairstep.evaluate import evaluate
from fvastairstep.lags import compare_evaluations, compare_lags
from fvastairstep.render import lag_table, reversal_lines


def test_consensus_is_best_at_lag_0_and_planner_is_best_at_lag_2(ev0, ev2):
    assert ev0.ranking()[0] == "consensus"
    assert ev2.ranking()[0] == "planner"
    assert ev0.overall.stats("consensus").wmape < ev0.overall.stats("planner").wmape
    assert ev2.overall.stats("planner").wmape < ev2.overall.stats("consensus").wmape


def test_the_reversal_is_flagged_with_intervals_that_exclude_zero(ev0, ev2):
    cmp = compare_evaluations(ev0, ev2)
    assert cmp.lags == (0, 2)
    assert cmp.best(0) == "consensus" and cmp.best(2) == "planner"
    pairs = {(r.first, r.second): r for r in cmp.reversals}
    r = pairs[("planner", "consensus")]
    assert (r.winner_early, r.winner_late) == ("consensus", "planner")
    # first = planner: gap = WMAPE(consensus) - WMAPE(planner); lag 0 negative, lag 2 positive.
    assert r.early.ci[1] < 0
    assert r.late.ci[0] > 0


def test_steps_whose_order_does_not_change_are_not_flagged(ev0, ev2):
    cmp = compare_evaluations(ev0, ev2)
    flagged = {frozenset((r.first, r.second)) for r in cmp.reversals}
    assert frozenset(("naive", "statistical")) not in flagged
    assert frozenset(("statistical", "planner")) not in flagged
    assert frozenset(("planner", "sales")) not in flagged


def test_compare_lags_runs_the_integrity_checks_and_needs_two_lags(store):
    cmp = compare_lags(store, (0, 2), resamples=200)
    assert [r.first for r in cmp.reversals] == ["planner"]
    with pytest.raises(ValueError, match="two different lags"):
        compare_lags(store, (2, 2))


def test_rendered_comparison_names_the_reversal(ev0, ev2):
    cmp = compare_evaluations(ev0, ev2)
    text = "\n".join(reversal_lines(cmp))
    assert "lag 0: consensus beats planner by" in text
    assert "lag 2: planner beats consensus by" in text
    table = lag_table(cmp)
    first_data_row = table.splitlines()[2].split()
    assert first_data_row[0] == "consensus" and first_data_row[2] == "1"


def test_no_reversal_between_lags_that_rank_alike(store):
    cmp = compare_evaluations(evaluate(store, 2, resamples=200), evaluate(store, 3, resamples=200))
    assert cmp.reversals == []
    assert reversal_lines(cmp) == ["No ranking reversal between lag 2 and lag 3."]
