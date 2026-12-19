"""The pendulum of Janssens et al. 2025 (Sec. IV-A): entry, knowledge, Table I reproduction,
and the durations method ``ddma.durations.reach`` in the comparison."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

from ddma import benchmarks  # noqa: E402
from ddma.catalogue._knowledge import knowledge  # noqa: E402
from ddma.comparison import Budget, compare  # noqa: E402
from ddma.comparison._core import sampled_entry  # noqa: E402
from ddma.comparison._tasks import proven_steps  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _repro():
    spec = importlib.util.spec_from_file_location(
        "cdc2025_janssens", ROOT / "reproductions" / "cdc2025_janssens.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_entry_sets_and_target():
    b = benchmarks.get("pendulum_janssens")
    assert b.spec.kind == "reach_avoid"
    F = b.spec.sets["target"]
    # the source's Fig. 2: pi -+ 17.5 pi / 180 (the printed lower end misses a pi)
    assert np.isclose(F.lo[0], np.pi - 17.5 * np.pi / 180)
    assert len(b.sets["X0"].points) == 5
    assert b.setup["tau"] * 2 == pytest.approx(0.1)


def test_knowledge_growth_bound_holds_on_samples():
    s = sampled_entry(benchmarks.get("pendulum_janssens"))
    k = knowledge(s)
    G = k.growth_bound
    assert G is not None and not G.certified  # Runge-Kutta step: error not bounded
    rng = np.random.default_rng(1)
    c = rng.uniform(s.sets["X"].lo, s.sets["X"].hi, size=(200, 2))
    r = np.array([0.05, 0.05])
    x = c + rng.uniform(-1, 1, size=c.shape) * r
    u = rng.uniform(-6, 6, size=(200, 1))
    d = np.abs(s.system.step(x, u) - s.system.step(c, u))
    bound = np.array([G(r, ui) for ui in u])
    assert np.all(d <= bound + 1e-9)


def test_variant_gets_no_knowledge():
    import dataclasses

    s = sampled_entry(benchmarks.get("pendulum_janssens"))
    other = dataclasses.replace(s.system, dynamics=lambda x, u, w=None: np.asarray(x) * 0.5)
    k = knowledge(dataclasses.replace(s, system=other))
    assert k.growth_bound is None and k.flow is None


def test_table_I_with_the_authors_matrix():
    m = _repro()
    *_, worst, n_target, n_start = m.pendulum_row("authors", (0.15,))
    assert worst == pytest.approx(81.47, abs=0.005)
    assert (n_target, n_start) == (95, 33)
    assert not np.isfinite(m.pendulum_row("authors", (0.2,))[2])
    assert m.pendulum_row("authors", m.P_MIXED)[2] == pytest.approx(65.70, abs=0.005)


def test_authors_matrix_is_not_a_growth_bound():
    m = _repro()
    rng = np.random.default_rng(0)
    assert m.escapes("authors", 0.15, rng, 2000) > 0.05
    assert m.escapes("sound", 0.15, rng, 2000) == 0.0


@pytest.fixture(scope="module")
def run():
    axes = [np.linspace(-6, 6, 9).tolist()]
    b = Budget(cells=20, n_test=500, options={"cells_per_axis": [93, 119], "input_axes": axes})
    R = compare(["pendulum_janssens"], ["ddma.durations.reach", "ddma.symbolic.flow_bound"], b)
    return {r.method: r for r in R.runs}


def test_durations_reach_in_the_comparison(run):
    r = run["ddma.durations.reach"]
    assert r.status == "ok", r.message
    m = r.metrics
    assert m["winning_fraction"] > run["ddma.symbolic.flow_bound"].metrics["winning_fraction"]
    assert m["reach_violation_rate"] == 0.0
    assert m["time_bound_violation_rate"] == 0.0


def test_hold_results_with_base_step_bounds():
    class Held:
        steps_bound_counts_held = True

        def hold_input(self, x):
            return np.zeros(1), 2

        def steps_bound(self, x):
            return np.full(len(np.atleast_2d(x)), 7.0)

    class Plain(Held):
        steps_bound_counts_held = False

    x = np.zeros((3, 2))
    assert np.all(proven_steps(Held(), x) == 7.0)
    assert proven_steps(Plain(), x) is None
