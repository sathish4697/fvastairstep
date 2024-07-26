"""Shared vocabulary: the S&OP steps, their order, and the product and customer hierarchy."""

from __future__ import annotations

# Each step revises the one before it. FVA of a step is measured against its predecessor.
STEPS: tuple[str, ...] = ("naive", "statistical", "planner", "sales", "consensus")
STEP_ORDER: dict[str, int] = {step: i for i, step in enumerate(STEPS)}

FAMILIES: tuple[str, ...] = ("milk", "yogurt", "oat drinks", "almond drinks")
FAMILY_CODES: dict[str, str] = {
    "milk": "MLK",
    "yogurt": "YOG",
    "oat drinks": "OAT",
    "almond drinks": "ALM",
}

CUSTOMERS: tuple[str, ...] = ("KEY-GROCER", "REGIONAL-A", "REGIONAL-B")
KEY_ACCOUNT = "KEY-GROCER"

# The frozen horizon: plants are locked this many weeks before the target week, so a version
# created later than this can no longer change what is made.
FROZEN_LAG = 2
ALL_LAGS: tuple[int, ...] = (0, 1, 2, 3, 4)

# An override counts as material from this share of the planner value.
MATERIAL_OVERRIDE = 0.10
LARGE_OVERRIDE = 0.25

BOOTSTRAP_BLOCK = 4
BOOTSTRAP_RESAMPLES = 2000
DEFAULT_SEED = 7


def prior_step(step: str) -> str | None:
    """The step a given step revises, or None for the first one."""
    i = STEP_ORDER[step]
    return STEPS[i - 1] if i > 0 else None
