"""Acceptance checks on the seeded data, with the metrics recomputed independently."""

from __future__ import annotations

import numpy as np
import pytest

from fvastairstep.domain import FAMILIES, STEPS


def test_overall_wmape_matches_a_direct_computation(data, ev2):
    actual = data.actuals[:, data.target_weeks]
    for step in STEPS:
        f = data.forecasts[2][step]
        expected = np.abs(f - actual).sum() / actual.sum()
        assert ev2.overall.stats(step).wmape == pytest.approx(expected, rel=1e-9)
        assert ev2.overall.stats(step).bias == pytest.approx(
            (f - actual).sum() / actual.sum(), rel=1e-9
        )


def test_scopes_are_overall_family_and_family_by_customer(ev2):
    assert len(ev2.of_kind("overall")) == 1
    assert [s.family for s in ev2.of_kind("family")] == list(FAMILIES)
    assert len(ev2.of_kind("family_customer")) == 12
    assert ev2.n_cells == 120 * 96 and ev2.n_weeks == 96
    assert ev2.block_length == 4 and ev2.resamples == 2000


def test_family_customer_scopes_add_up_to_the_overall_numbers(data, ev2):
    actual = data.actuals[:, data.target_weeks]
    for step in STEPS:
        weighted = 0.0
        for scope in ev2.of_kind("family_customer"):
            rows = (data.family == scope.family) & (data.customer == scope.customer)
            weighted += scope.stats(step).wmape * actual[rows].sum()
        assert weighted / actual.sum() == pytest.approx(ev2.overall.stats(step).wmape)
    assert sum(s.n_cells for s in ev2.of_kind("family_customer")) == ev2.n_cells


def test_planner_adds_value_over_statistical_at_lag_2(ev2):
    planner = ev2.overall.stats("planner")
    lo, hi = planner.fva_prior_ci
    assert planner.fva_prior > 0.05
    assert lo > 0
    assert planner.verdict == "adds value"


def test_statistical_and_planner_beat_naive_with_intervals_above_zero(ev2):
    for step in ("statistical", "planner"):
        s = ev2.overall.stats(step)
        assert s.fva_naive_ci[0] > 0


def test_oat_drinks_at_the_key_account_sales_makes_the_forecast_worse(ev2):
    scope = ev2.scope("family_customer", "oat drinks", "KEY-GROCER")
    sales = scope.stats("sales")
    assert sales.fva_prior < 0
    assert sales.fva_prior_ci[1] < 0
    assert sales.verdict == "harmful"


def test_that_sales_step_is_biased_20_percent_high_on_regular_weeks(ev2):
    scope = ev2.scope("family_customer", "oat drinks", "KEY-GROCER")
    assert 0.15 <= scope.stats("sales").bias_nonpromo <= 0.25
    assert scope.stats("planner").bias_nonpromo == pytest.approx(0.0, abs=0.03)


def test_other_segments_do_not_show_a_20_percent_bias(ev2):
    for scope in ev2.of_kind("family_customer"):
        if (scope.family, scope.customer) != ("oat drinks", "KEY-GROCER"):
            assert abs(scope.stats("sales").bias_nonpromo) < 0.06


def test_overall_sales_is_harmful_and_planner_is_the_most_accurate_step(ev2):
    assert ev2.overall.stats("sales").verdict == "harmful"
    assert ev2.ranking()[0] == "planner"
    assert ev2.ranking()[-1] == "naive"


def test_a_step_with_an_interval_straddling_zero_is_not_called_harmful(ev2):
    verdicts = {s.verdict for sc in ev2.of_kind("family_customer") for s in sc.steps}
    assert "not distinguishable from zero" in verdicts
    straddling = [
        s
        for sc in ev2.of_kind("family_customer")
        for s in sc.steps
        if s.fva_prior_ci and s.fva_prior_ci[0] <= 0 <= s.fva_prior_ci[1]
    ]
    assert straddling and all(s.verdict == "not distinguishable from zero" for s in straddling)


def test_fva_vs_naive_is_the_difference_of_the_wmapes(ev2):
    naive = ev2.overall.stats("naive").wmape
    for step in STEPS[1:]:
        s = ev2.overall.stats(step)
        assert s.fva_naive == pytest.approx(naive - s.wmape)


def test_fva_chain_telescopes_to_fva_vs_naive(ev2):
    total = sum(s.fva_prior for s in ev2.overall.steps if s.fva_prior is not None)
    assert total == pytest.approx(ev2.overall.stats("consensus").fva_naive)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_planted_properties_are_recovered_for_other_seeds(seed):
    from fvastairstep.evaluate import evaluate
    from fvastairstep.overrides import build_override_log
    from fvastairstep.store import SnapshotStore
    from fvastairstep.synth import SynthConfig, generate

    with SnapshotStore.from_synthetic(generate(SynthConfig(seed=seed))) as store:
        ev2, ev0 = evaluate(store, 2, resamples=300), evaluate(store, 0, resamples=300)
        assert ev2.overall.stats("planner").fva_prior_ci[0] > 0
        oat = ev2.scope("family_customer", "oat drinks", "KEY-GROCER").stats("sales")
        assert oat.fva_prior_ci[1] < 0 and 0.15 <= oat.bias_nonpromo <= 0.25
        assert ev0.ranking()[0] == "consensus" and ev2.ranking()[0] == "planner"
        log = build_override_log(store.eval_frame(2))
        assert log.toward_actual[log.direction == "up"].mean() < 0.45
        assert log.toward_actual[log.direction == "down"].mean() > 0.60
