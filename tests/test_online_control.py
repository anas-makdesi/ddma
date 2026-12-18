"""The ``online_control`` task of the comparison harness (closed-loop learning controllers)
and its two built-in methods, ``ddma.compatible_mpc`` (ADHS 2024) and
``ddma.compatible_mpc.frozen`` (the same MPC without learning)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from ddma import benchmarks
from ddma import comparison as cmp
from ddma.benchmarks import Benchmark, Box, Source, Specification
from ddma.catalogue import GuaranteeSummary, Outcome
from ddma.catalogue._knowledge import Knowledge, knowledge
from ddma.comparison._core import Metric
from ddma.core import DiscreteTime, DiscreteTimeSystem, UnionSet
from ddma.methods.compatible_mpc_recipe import increment_form

W = 0.05


def _step(x, u, w):
    return x + u + w


def _ring(laps=3, avoid=True, start=(9.5, 0.5)) -> Benchmark:
    """x+ = x + u + w on [0, 10]^2, |u| <= 1, |w| <= 0.05, period 0.2 s: visit two corners
    in turn from (9.5, 0.5), a central block between them (a test entry, not from a source)."""
    X, U = Box([0.0, 0.0], [10.0, 10.0]), Box([-1.0, -1.0], [1.0, 1.0])
    sets = {"a": Box([0.0, 0.0], [1.0, 1.0]), "b": Box([9.0, 9.0], [10.0, 10.0])}
    if avoid:
        sets["avoid"] = UnionSet([Box([4.0, 4.0], [6.0, 6.0])])
    system = DiscreteTimeSystem(
        _step, X, U, disturbance=Box([-W] * 2, [W] * 2), time=DiscreteTime(period=0.2)
    )
    return Benchmark(
        id="test_ring",
        catalogue_id="T",
        title="test",
        system=system,
        sets={"X": X, "U": U},
        spec=Specification("ltl", sets),
        tags=set(),
        source=Source("makdesi2024online", "test entry, not from the source"),
        setup={"visit_order": ["a", "b"], "laps": laps, "start": list(start)},
    )


class Greedy:
    """Steps straight to the goal's centre (through the block if it lies on the way: the
    test of the unsafe count); learns the mean of u - (x+ - x) as a bias."""

    def __init__(self, bias=0.0, slow_first=0):
        self.bias, self.n, self.slow_first = bias, 0, slow_first
        self.learnt = 0

    def act(self, x, goal):
        c = 0.5 * (np.asarray(goal.lo) + np.asarray(goal.hi))
        u = np.clip(c - x, -1, 1)
        if self.slow_first > 0:  # the first steps at half speed (a lap that gets faster)
            self.slow_first -= 1
            u = 0.5 * u
        return u

    def learn(self, x, u, x_next):
        self.learnt += 1
        self.bias += ((x_next - x - u) - self.bias) / self.learnt

    def predict(self, X, U):
        return X + U + self.bias


def _register_greedy(name, make, task="online_control"):
    @cmp.register(name, task=task, sources=[])
    def _(view, ctx):
        return Outcome(GuaranteeSummary("specification_satisfied"), make(), {})

    return name


@pytest.fixture
def greedy():
    names = []

    def add(name, make):
        names.append(_register_greedy(name, make))
        return name

    yield add
    for n in names:
        cmp.unregister(n)


def test_task_runs_laps_counts_unsafe_steps_and_refutes(greedy):
    entry = _ring(laps=3)
    name = greedy("test.greedy", Greedy)
    r = cmp.run_method(name, entry, cmp.Budget(n_data=10), raise_errors=True)
    m = r.metrics
    assert r.status == "ok" and m["laps_completed"] == 3
    laps = m["steps_per_lap"]
    assert len(laps) == 3 and laps[0] == m["steps_first_lap"] and laps[-1] == m["steps_last_lap"]
    # a lap is a full cycle a -> b -> a; the leg from the start to a belongs to no lap
    assert m["n_steps"] > sum(laps) and all(16 <= n <= 22 for n in laps)
    # the straight line from region a to region b crosses the block
    assert m["unsafe_steps"] > 0 and r.refuted.startswith("unsafe_steps")
    assert 0 <= m["steps_over_period"] <= 1 and m["time_per_step"] >= 0
    # the bias of a zero-mean disturbance is learnt: the prediction error is about |w|
    # (divided by the width 10 of X per coordinate)
    assert m["prediction_error_visited"] < 2 * W / 10
    assert all(e < 2 * W for e in m["prediction_error_visited_per_state"])
    assert m["prediction_undefined_fraction"] == 0
    assert "stopped" not in m


def test_lap_improvement_and_safe_run(greedy):
    entry = _ring(laps=2, avoid=False)
    name = greedy("test.greedy_slow", lambda: Greedy(slow_first=20))
    r = cmp.run_method(name, entry, cmp.Budget(n_data=10), raise_errors=True)
    m = r.metrics
    assert m["unsafe_steps"] == 0 and r.refuted is None
    assert m["steps_first_lap"] > m["steps_last_lap"] and m["lap_improvement"] > 1


def test_run_stops_without_input_and_options_override_laps(greedy):
    class Refuses(Greedy):
        def act(self, x, goal):
            return None if self.learnt >= 3 else super().act(x, goal)

    name = greedy("test.refuses", Refuses)
    r = cmp.run_method(name, _ring(), cmp.Budget(n_data=10), raise_errors=True)
    assert r.metrics["n_steps"] == 3 and "no certified input at step 4" in r.metrics["stopped"]
    assert r.metrics["laps_completed"] == 0 and "steps_last_lap" not in r.metrics
    name2 = greedy("test.greedy_one_lap", Greedy)
    r = cmp.run_method(name2, _ring(laps=5), cmp.Budget(n_data=10, options={"laps": 1}))
    assert r.metrics["laps_completed"] == 1
    r = cmp.run_method(name2, _ring(laps=5), cmp.Budget(n_data=10, options={"max_steps": 4}))
    assert r.metrics["n_steps"] == 4 and "step limit 4" in r.metrics["stopped"]


def test_scores_are_an_open_list(greedy):
    name = greedy("test.greedy_scores", Greedy)
    score = cmp.OnlineScore(
        Metric(
            "test_mean_speed",
            "mean |u| over the run",
            "",
            "higher",
            family="outcome",
            kind="semantic",
        ),
        lambda run, ctx: float(np.abs(run["inputs"]).mean()),
    )
    cmp.register_online_score(score)
    try:
        with pytest.raises(ValueError, match="already registered"):
            cmp.register_online_score(score)
        r = cmp.run_method(name, _ring(laps=1), cmp.Budget(n_data=10))
        assert 0 < r.metrics["test_mean_speed"] <= 1
    finally:
        cmp.retire_online_score("test_mean_speed")
    r = cmp.run_method(name, _ring(laps=1), cmp.Budget(n_data=10))
    assert "test_mean_speed" not in r.metrics


def test_a_start_inside_the_first_goal_is_its_visit(greedy):
    name = greedy("test.greedy_start_in_a", Greedy)
    entry = _ring(laps=2, avoid=False, start=(0.5, 0.5))
    run = cmp.run_online(entry, Greedy(), cmp.online_scenario(entry), np.random.default_rng(0))
    assert run["visits"][0] == (0, "a") and len(run["visits"]) == 5
    r = cmp.run_method(name, entry, cmp.Budget(n_data=10))
    laps = r.metrics["steps_per_lap"]
    assert len(laps) == 2 and r.metrics["n_steps"] == sum(laps)


def test_solver_failure_gives_no_input():
    from ddma.methods.compatible_mpc import LearningMPC

    class Fails:
        model = controller = None

        def solve(self, x, rng):
            raise RuntimeError("no feasible sequence found")

    class Inside:
        def contains(self, x):
            return np.ones(len(x), bool)

    mpc = Fails()
    mpc.controller = Inside()
    ctl = LearningMPC(mpc, lambda goal: None, np.random.default_rng(0))
    assert ctl.act([0.0, 0.0, 0.0], None) is None and "no feasible" in ctl.failure


def test_task_applies_only_with_a_scenario():
    task = cmp.tasks()["online_control"]
    assert task.applies(_ring()) is None
    assert "scenario" in task.applies(benchmarks.get("lorenz_tac"))
    assert task.applies(benchmarks.get("unicycle_mpc_online")) is None
    sc = cmp.online_scenario(benchmarks.get("unicycle_mpc_online"))
    assert sc.order == ("red", "yellow", "green", "blue") and sc.laps == 10
    assert sc.periodic == {2: pytest.approx(2 * np.pi)}
    assert sc.avoid.contains([[1.0, 2.5, 0.0], [2.5, 2.5, 0.0]]).tolist() == [True, False]


def test_unicycle_knowledge_is_the_increment_of_the_reproduction():
    import runpy

    k = knowledge(benchmarks.get("unicycle_mpc_online"))
    A_lo, A_hi, B_lo, B_hi, feats = increment_form(k, 3)
    path = Path(__file__).resolve().parents[1] / "reproductions" / "adhs2024_online_mpc.py"
    ref = runpy.run_path(str(path), run_name="not_main")["derivative_bounds"]()
    for a, b in zip((A_lo, A_hi, B_lo, B_hi), ref):
        assert np.allclose(a, b)
    assert feats == [[2, 3], [2, 3], [3, 4]]
    assert "periodic={2: 6.28" in repr(k)
    assert "periodic" not in repr(Knowledge())  # stored keys of other entries unchanged
    assert isinstance(increment_form(Knowledge(), 3), str)


@pytest.fixture(scope="module")
def unicycle_runs():
    names = ("ddma.compatible_mpc", "ddma.compatible_mpc.frozen")
    res = cmp.compare(["unicycle_mpc_online"], names)
    return {r.method: r for r in res.runs}


def test_builtin_methods_on_the_unicycle(unicycle_runs):
    online, frozen = (
        unicycle_runs["ddma.compatible_mpc"],
        unicycle_runs["ddma.compatible_mpc.frozen"],
    )
    for r in (online, frozen):
        assert r.status == "ok", r.message
        assert r.metrics["unsafe_steps"] == 0 and r.refuted is None and r.vacuous is None
        assert r.metrics["laps_completed"] == 1
        assert r.record is not None and r.record.kind == "learning_controller"
    # same start data, same controller at the start
    assert online.metrics["representation_size"] == frozen.metrics["representation_size"]
    # learning from the run improves the prediction where the vehicle drove (quick budget:
    # 0.0091 against 0.033)
    assert (
        online.metrics["prediction_error_visited"]
        < 0.5 * frozen.metrics["prediction_error_visited"]
    )


def test_reproduction_script_gives_the_harness_numbers(unicycle_runs):
    path = Path(__file__).resolve().parents[1] / "reproductions" / "online_control_compare.py"
    spec = importlib.util.spec_from_file_location("online_control_compare", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    m, run, _ = mod.run_one("ddma.compatible_mpc.frozen", "quick")
    h = unicycle_runs["ddma.compatible_mpc.frozen"].metrics
    for k in ("n_steps", "steps_per_lap", "unsafe_steps", "prediction_error_visited"):
        assert m[k] == h[k], k
    assert len(run["states"]) == m["n_steps"] + 1
