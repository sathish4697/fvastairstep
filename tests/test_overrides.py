from __future__ import annotations

import numpy as np
import pytest

from fvastairstep.evaluate import evaluate_frame
from fvastairstep.overrides import build_override_log, size_class, summarise
from fvastairstep.store import EvalFrame


def hand_frame() -> EvalFrame:
    planner = np.array([100.0, 100.0, 100.0, 100.0])
    sales = np.array([110.0, 80.0, 125.0, 100.0])
    actual = np.array([108.0, 85.0, 100.0, 100.0])
    n = 4
    return EvalFrame(
        lag=2,
        sku=np.array(["A"] * n),
        family=np.array(["milk"] * n),
        customer=np.array(["KEY-GROCER"] * n),
        key_account=np.ones(n, dtype=bool),
        week=np.array([1, 2, 3, 4]),
        promo=np.zeros(n, dtype=bool),
        actual=actual,
        forecast={
            "naive": planner,
            "statistical": planner,
            "planner": planner,
            "sales": sales,
            "consensus": sales,
        },
    )


def test_override_classification_by_direction_size_and_hit():
    log = build_override_log(hand_frame())
    assert list(log.cell) == [0, 1, 2]  # the unchanged cell is not an override
    assert list(log.direction) == ["up", "down", "up"]
    np.testing.assert_allclose(log.pct_change, [0.10, -0.20, 0.25])
    assert list(log.size_class) == ["10-25%", "10-25%", ">=25%"]
    assert list(log.toward_actual) == [True, True, False]


def test_size_class_boundaries():
    pct = np.array([0.0999, 0.10, -0.10, 0.2499, 0.25, -0.40])
    assert list(size_class(pct)) == ["<10%", "10-25%", "10-25%", "10-25%", ">=25%", ">=25%"]


def test_hit_rate_and_fva_by_direction_on_the_hand_fixture():
    frame = hand_frame()
    ev = evaluate_frame(frame, seed=1, block_length=2, resamples=300)
    rows = {(r.direction, r.size_class): r for r in summarise(build_override_log(frame), ev)}
    up, down, everything = rows[("up", "all")], rows[("down", "all")], rows[("all", "all")]
    assert (up.count, down.count, everything.count) == (2, 1, 3)
    assert up.hit_rate == 0.5 and down.hit_rate == 1.0
    # Up cells: planner errors 8 + 0, sales errors 2 + 25, actual 208.
    assert up.fva == pytest.approx((8 - 27) / 208)
    # Down cell: planner error 15, sales error 5, actual 85.
    assert down.fva == pytest.approx(10 / 85)
    assert everything.fva == pytest.approx(((8 + 15) - (27 + 5)) / (208 + 85))
    assert ("up", ">=25%") in rows and ("down", "<10%") not in rows


def test_upward_overrides_rarely_help_and_downward_ones_usually_do(frame2, ev2):
    stats = {(r.direction, r.size_class): r for r in summarise(build_override_log(frame2), ev2)}
    assert stats[("up", "all")].hit_rate < 0.45
    assert stats[("down", "all")].hit_rate > 0.60
    assert stats[("up", "all")].verdict == "damages"
    assert stats[("up", "all")].fva_ci[1] < 0


def test_hit_rates_match_an_independent_count(data, frame2, ev2):
    actual = data.actuals[:, data.target_weeks]
    p, s = data.forecasts[2]["planner"], data.forecasts[2]["sales"]
    changed = s != p
    toward = np.abs(s - actual) < np.abs(p - actual)
    stats = {(r.direction, r.size_class): r for r in summarise(build_override_log(frame2), ev2)}
    assert stats[("up", "all")].count == int((changed & (s > p)).sum())
    assert stats[("up", "all")].hit_rate == pytest.approx(toward[changed & (s > p)].mean())
    assert stats[("down", "all")].hit_rate == pytest.approx(toward[changed & (s < p)].mean())


def test_key_account_oat_overrides_are_all_upward_and_20_percent(frame2):
    log = build_override_log(frame2)
    sel = log.key_account & (log.family == "oat drinks") & ~log.promo
    assert sel.sum() > 800
    assert set(log.direction[sel]) == {"up"}
    np.testing.assert_allclose(log.pct_change[sel], 0.20, atol=0.001)
    assert log.toward_actual[sel].mean() < 0.35


def test_hit_rate_ordering_holds_at_every_lag(store):
    for lag in (1, 3, 4):
        frame = store.eval_frame(lag)
        log = build_override_log(frame)
        up, down = log.direction == "up", log.direction == "down"
        assert log.toward_actual[up].mean() < 0.45
        assert log.toward_actual[down].mean() > 0.60
