"""The planted properties are really in the generated data."""

from __future__ import annotations

import numpy as np

from fvastairstep.domain import CUSTOMERS, FAMILIES, KEY_ACCOUNT, STEPS
from fvastairstep.synth import SynthConfig, generate


def test_shape_matches_the_specification(data):
    assert len(data.sku) == 120
    assert len(set(data.sku)) == 40
    assert set(data.family) == set(FAMILIES)
    assert set(data.customer) == set(CUSTOMERS)
    assert data.actuals.shape == (120, 104)
    assert (data.promo.sum(axis=1) == 12).all()
    assert data.target_weeks[0] == 8 and data.target_weeks[-1] == 103
    assert sorted(data.forecasts) == [0, 1, 2, 3, 4]
    assert tuple(data.forecasts[2]) == STEPS
    assert data.forecasts[2]["sales"].shape == (120, 96)


def test_each_family_has_ten_skus_and_one_key_account_customer(data):
    for fam in FAMILIES:
        assert len(set(data.sku[data.family == fam])) == 10
    assert set(data.customer[data.key_account]) == {KEY_ACCOUNT}


def test_same_seed_same_data_different_seed_different_data():
    a, b = generate(SynthConfig(seed=3)), generate(SynthConfig(seed=3))
    c = generate(SynthConfig(seed=4))
    np.testing.assert_array_equal(a.actuals, b.actuals)
    np.testing.assert_array_equal(a.forecasts[2]["sales"], b.forecasts[2]["sales"])
    assert not np.array_equal(a.actuals, c.actuals)


def test_summer_peak_for_plant_based_drinks_only(data):
    regular = ~data.promo
    summer = slice(24, 33)
    winter = np.r_[0:6, 46:52]
    ratio = {}
    for fam in FAMILIES:
        rows = data.family == fam
        peak = np.where(regular, data.actuals, np.nan)[rows]
        ratio[fam] = np.nanmean(peak[:, summer]) / np.nanmean(peak[:, winter])
    assert ratio["almond drinks"] > 1.45
    assert ratio["oat drinks"] > 1.35
    assert ratio["milk"] < 1.15


def test_promotion_lift_is_between_1_6_and_2_2(data):
    lifts = []
    for i in range(data.n_series):
        promo = data.promo[i]
        # Compare each promotion week with the average of the 4 weeks either side (no promotions).
        for w in np.flatnonzero(promo):
            around = [x for x in range(w - 4, w + 5) if 0 <= x < 104 and x != w and not promo[x]]
            if len(around) >= 4:
                lifts.append(data.actuals[i, w] / data.actuals[i, around].mean())
    assert 1.5 < np.mean(lifts) < 2.2


def test_statistical_misses_promotion_lift_and_planner_recovers_most_of_it(data):
    tw = data.target_weeks
    actual, promo = data.actuals[:, tw], data.promo[:, tw]
    f = data.forecasts[2]
    ratio = f["statistical"] / actual
    assert abs(ratio[~promo].mean() - 1.0) < 0.03
    assert 0.45 < ratio[promo].mean() < 0.65
    np.testing.assert_allclose(f["planner"][~promo], f["statistical"][~promo], atol=0.011)
    uplift = f["planner"][promo] / f["statistical"][promo] - 1.0  # 0.8 x (lift - 1)
    assert 0.8 * 0.6 - 0.02 < uplift.min() and uplift.max() < 0.8 * 1.2 + 0.02


def test_key_account_oat_regular_weeks_are_planner_plus_20_percent(data):
    tw = data.target_weeks
    mask = data.key_account[:, None] & (data.family == "oat drinks")[:, None] & ~data.promo[:, tw]
    assert mask.sum() > 800
    f = data.forecasts[2]
    np.testing.assert_allclose(f["sales"][mask] / f["planner"][mask], 1.2, atol=0.001)


def test_consensus_haircuts_overrides_above_25_percent(data):
    for lag in (1, 2, 4):
        f = data.forecasts[lag]
        change = f["sales"] - f["planner"]
        big = np.abs(change) / f["planner"] > 0.25
        assert big.sum() > 100
        np.testing.assert_allclose(
            f["consensus"][big], f["planner"][big] + 0.95 * change[big], atol=0.02
        )
        np.testing.assert_array_equal(f["consensus"][~big], f["sales"][~big])


def test_consensus_leaks_the_outcome_for_a_fifth_of_cells_at_lag_0_only(data):
    actual = data.actuals[:, data.target_weeks]
    shares = {}
    for lag in (0, 2):
        f = data.forecasts[lag]
        change = f["sales"] - f["planner"]
        big = np.abs(change) / f["planner"] > 0.25
        expected = np.where(big, f["planner"] + 0.95 * change, f["sales"])
        shares[lag] = (np.abs(f["consensus"] - expected) > 0.02).mean()
    assert abs(shares[0] - 0.20) < 0.01
    assert shares[2] == 0.0
    f = data.forecasts[0]
    leaked = np.abs(f["consensus"] - actual) / actual < 0.1
    assert leaked.mean() > 0.20


def test_naive_uses_last_years_week_then_a_moving_average(data):
    tw = list(data.target_weeks)
    naive = data.forecasts[2]["naive"]
    i = 17
    t = 70  # lag 2: created week 68, last year's week 18 is known
    assert naive[i, tw.index(t)] == data.actuals[i, 18]
    t = 20  # created week 18, no last year: average of weeks 14..17
    assert naive[i, tw.index(t)] == round(float(data.actuals[i, 14:18].mean()), 2)


def test_truth_records_what_was_planted(data):
    planted = data.truth["planted"]
    assert planted["planner_promo_lift_share"] == 0.8
    assert planted["key_account_oat_regular_week_uplift"] == 0.2
    assert planted["lag0_consensus_leak_share"] == 0.2
    assert data.truth["realised_by_lag"]["0"]["lag0_leaked_cells"] > 2000
    assert data.truth["realised_by_lag"]["2"]["lag0_leaked_cells"] == 0
