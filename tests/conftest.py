from __future__ import annotations

import numpy as np
import pytest

from fvastairstep.evaluate import evaluate
from fvastairstep.store import SnapshotStore
from fvastairstep.synth import SyntheticData, generate


@pytest.fixture(scope="session")
def data() -> SyntheticData:
    return generate()


@pytest.fixture(scope="session")
def store(data: SyntheticData):
    with SnapshotStore.from_synthetic(data) as s:
        yield s


@pytest.fixture(scope="session")
def ev2(store):
    return evaluate(store, 2)


@pytest.fixture(scope="session")
def ev0(store):
    return evaluate(store, 0)


@pytest.fixture(scope="session")
def frame2(store):
    return store.eval_frame(2)


@pytest.fixture(scope="session")
def db_path(data: SyntheticData, tmp_path_factory) -> str:
    path = tmp_path_factory.mktemp("store") / "fva.duckdb"
    SnapshotStore.from_synthetic(data, path).close()
    return str(path)


def build_fixture_store(
    actual,
    steps: dict[str, list[float]],
    *,
    lag: int = 2,
    sku: str = "ALM-01",
    customer: str = "KEY-GROCER",
    family: str = "almond drinks",
) -> SnapshotStore:
    """A one-series store with the given actuals and one version per step per week."""
    n = len(actual)
    s = SnapshotStore()
    s.create_schema()
    s.add_actuals(
        np.array([sku]),
        np.array([family]),
        np.array([customer]),
        np.array([False]),
        np.array([actual], dtype=float),
        np.zeros((1, n), dtype=bool),
    )
    weeks = np.arange(n) + 10
    # Re-key the actuals so target weeks 10.. line up with the versions.
    s.con.execute("UPDATE actuals SET target_week = target_week + 10")
    for step, values in steps.items():
        s.add_versions(
            np.array([sku]),
            np.array([customer]),
            weeks,
            step,
            lag,
            np.array([values], dtype=float),
        )
    return s
