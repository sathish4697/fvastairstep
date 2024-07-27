"""Seeded generator for the demand-review snapshots, with known properties planted in them.

Planted properties (recorded in `truth.json` and recovered by the tests):

* the statistical forecast knows level and season but misses promotion lift;
* the planner adds 80% of the lift from the promotion calendar;
* sales overrides at the key account for oat drinks are +20% on non-promotion weeks;
* every other downward override moves toward the actual 70% of the time, every other upward
  override is noise unrelated to the actual;
* consensus is sales with a 5% haircut on overrides above 25%;
* at lag 0 only, consensus takes near-actual information for 20% of cells.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .domain import (
    ALL_LAGS,
    CUSTOMERS,
    FAMILIES,
    FAMILY_CODES,
    KEY_ACCOUNT,
    LARGE_OVERRIDE,
    MATERIAL_OVERRIDE,
    STEPS,
)
from .naive import naive_forecast

# Weekly cases for one SKU at a regular customer, and the amplitude of the summer peak.
FAMILY_LEVEL = {"milk": 900.0, "yogurt": 520.0, "oat drinks": 420.0, "almond drinks": 260.0}
FAMILY_SEASON = {"milk": 0.04, "yogurt": 0.10, "oat drinks": 0.25, "almond drinks": 0.30}
CUSTOMER_SCALE = {"KEY-GROCER": 1.8, "REGIONAL-A": 1.0, "REGIONAL-B": 0.75}


@dataclass(frozen=True)
class SynthConfig:
    seed: int = 7
    n_weeks: int = 104
    first_target_week: int = 8
    skus_per_family: int = 10
    lags: tuple[int, ...] = ALL_LAGS
    promo_weeks: int = 12
    lift_range: tuple[float, float] = (1.6, 2.2)
    demand_noise: float = 0.10
    stat_noise_base: float = 0.05
    stat_noise_per_lag: float = 0.01
    planner_lift_share: float = 0.80
    key_account_uplift: float = 0.20
    up_rate: float = 0.05
    down_rate: float = 0.15
    down_hit_share: float = 0.70
    override_range: tuple[float, float] = (0.10, 0.40)
    haircut_threshold: float = 0.25
    haircut: float = 0.05
    lag0_leak_share: float = 0.20
    lag0_leak_noise: float = 0.02


@dataclass
class SyntheticData:
    config: SynthConfig
    sku: np.ndarray
    family: np.ndarray
    customer: np.ndarray
    key_account: np.ndarray
    actuals: np.ndarray  # (n_series, n_weeks)
    promo: np.ndarray  # (n_series, n_weeks) bool
    target_weeks: np.ndarray
    forecasts: dict[int, dict[str, np.ndarray]]  # lag -> step -> (n_series, n_targets)
    truth: dict = field(default_factory=dict)

    @property
    def n_series(self) -> int:
        return len(self.sku)


def _series_index(cfg: SynthConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sku, family, customer = [], [], []
    for fam in FAMILIES:
        for k in range(1, cfg.skus_per_family + 1):
            for cust in CUSTOMERS:
                sku.append(f"{FAMILY_CODES[fam]}-{k:02d}")
                family.append(fam)
                customer.append(cust)
    return np.array(sku), np.array(family), np.array(customer)


def _stream(cfg: SynthConfig, *keys: int) -> np.random.Generator:
    return np.random.default_rng([cfg.seed, *keys])


def _demand(cfg: SynthConfig, family: np.ndarray, customer: np.ndarray):
    """Expected demand, promotion calendar and lift, and the realised actuals."""
    n, weeks = len(family), cfg.n_weeks
    rng = _stream(cfg, 1)
    sku_scale = rng.lognormal(0.0, 0.35, size=n)
    level = np.array([FAMILY_LEVEL[f] for f in family]) * np.array(
        [CUSTOMER_SCALE[c] for c in customer]
    )
    base = level * sku_scale
    t = np.arange(weeks)
    amp = np.array([FAMILY_SEASON[f] for f in family])[:, None]
    # Peak in week 28 (mid-summer), 52-week cycle.
    season = 1.0 + amp * np.sin(2 * np.pi * (t[None, :] - 15) / 52.0)
    expected = base[:, None] * season

    promo = np.zeros((n, weeks), dtype=bool)
    lift = np.ones((n, weeks))
    for i in range(n):
        wk = rng.choice(weeks, size=cfg.promo_weeks, replace=False)
        promo[i, wk] = True
        lift[i, wk] = rng.uniform(*cfg.lift_range, size=cfg.promo_weeks)

    sigma = cfg.demand_noise
    noise = rng.lognormal(-0.5 * sigma**2, sigma, size=(n, weeks))
    actuals = np.rint(expected * lift * noise)
    return expected, promo, lift, actuals


def _sales(
    cfg: SynthConfig,
    planner: np.ndarray,
    actual: np.ndarray,
    key_oat_regular: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sales overrides on top of the planner, per the planted rules."""
    sales = planner.copy()
    lo, hi = cfg.override_range

    sales[key_oat_regular] = planner[key_oat_regular] * (1.0 + cfg.key_account_uplift)

    free = ~key_oat_regular
    gap = (planner - actual) / planner  # > 0: planner above the actual
    hit_pool = free & (gap > lo)
    miss_pool = free & (gap <= 0.0)
    p_hit = cfg.down_rate * cfg.down_hit_share * free.mean() / max(hit_pool.mean(), 1e-9)
    p_miss = cfg.down_rate * (1 - cfg.down_hit_share) * free.mean() / max(miss_pool.mean(), 1e-9)
    down_hit = hit_pool & (rng.random(planner.shape) < p_hit)
    down_miss = miss_pool & (rng.random(planner.shape) < p_miss)
    size_hit = rng.uniform(lo, np.maximum(lo, np.minimum(hi, 1.5 * gap)))
    size_miss = rng.uniform(lo, hi, size=planner.shape)
    sales = np.where(down_hit, planner * (1.0 - size_hit), sales)
    sales = np.where(down_miss, planner * (1.0 - size_miss), sales)

    up = free & ~down_hit & ~down_miss & (rng.random(planner.shape) < cfg.up_rate)
    size_up = rng.uniform(lo, hi, size=planner.shape)
    return np.where(up, planner * (1.0 + size_up), sales)


def _consensus(
    cfg: SynthConfig,
    planner: np.ndarray,
    sales: np.ndarray,
    actual: np.ndarray,
    lag: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, int]:
    change = sales - planner
    big = np.abs(change) / planner > cfg.haircut_threshold
    consensus = np.where(big, planner + (1.0 - cfg.haircut) * change, sales)
    leaked = 0
    if lag == 0:
        leak = rng.random(planner.shape) < cfg.lag0_leak_share
        near = actual * (1.0 + rng.normal(0.0, cfg.lag0_leak_noise, size=planner.shape))
        consensus = np.where(leak, near, consensus)
        leaked = int(leak.sum())
    return consensus, leaked


def generate(cfg: SynthConfig | None = None) -> SyntheticData:
    cfg = cfg or SynthConfig()
    sku, family, customer = _series_index(cfg)
    key = customer == KEY_ACCOUNT
    expected, promo, lift, actuals = _demand(cfg, family, customer)
    targets = np.arange(cfg.first_target_week, cfg.n_weeks)
    exp_t, promo_t, lift_t, act_t = (m[:, targets] for m in (expected, promo, lift, actuals))
    key_oat_regular = key[:, None] & (family == "oat drinks")[:, None] & ~promo_t

    forecasts: dict[int, dict[str, np.ndarray]] = {}
    realised: dict[str, dict] = {}
    for lag in cfg.lags:
        rng = _stream(cfg, 100 + lag)
        naive = np.column_stack([naive_forecast(actuals, int(t), int(t) - lag) for t in targets])
        sigma = cfg.stat_noise_base + cfg.stat_noise_per_lag * lag
        statistical = np.maximum(exp_t * (1.0 + rng.normal(0.0, sigma, size=exp_t.shape)), 1.0)
        planner = statistical * (1.0 + cfg.planner_lift_share * (lift_t - 1.0))
        sales = _sales(cfg, planner, act_t, key_oat_regular, rng)
        consensus, leaked = _consensus(cfg, planner, sales, act_t, lag, rng)
        forecasts[lag] = {
            step: np.round(values, 2)
            for step, values in zip(
                STEPS, (naive, statistical, planner, sales, consensus), strict=True
            )
        }
        change = sales - planner
        realised[str(lag)] = {
            "overrides": int((np.abs(change) > 0).sum()),
            "key_account_oat_regular_cells": int(key_oat_regular.sum()),
            "lag0_leaked_cells": leaked,
        }

    truth = {
        "seed": cfg.seed,
        "series": int(len(sku)),
        "weeks_of_actuals": cfg.n_weeks,
        "target_weeks": [int(targets[0]), int(targets[-1])],
        "planted": {
            "planner_promo_lift_share": cfg.planner_lift_share,
            "key_account_oat_regular_week_uplift": cfg.key_account_uplift,
            "downward_override_hit_share": cfg.down_hit_share,
            "consensus_haircut": cfg.haircut,
            "consensus_haircut_threshold": cfg.haircut_threshold,
            "lag0_consensus_leak_share": cfg.lag0_leak_share,
            "material_override": MATERIAL_OVERRIDE,
            "large_override": LARGE_OVERRIDE,
        },
        "realised_by_lag": realised,
        "config": asdict(cfg),
    }
    return SyntheticData(
        config=cfg,
        sku=sku,
        family=family,
        customer=customer,
        key_account=key,
        actuals=actuals,
        promo=promo,
        target_weeks=targets,
        forecasts=forecasts,
        truth=truth,
    )
