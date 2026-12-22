"""IntervalMDP.jl as an outside solver (ddma.tools.probabilistic).

Most tests check the model arrays, the file format and what ddma sends and reads back, with
a Python stand-in for the tool that reads the same files. The tests marked ``tools`` run
IntervalMDP.jl itself (workflow ``outside-tools-intervalmdp.yml``) and compare it with the
reference below.
"""

from __future__ import annotations

import os
import subprocess
import warnings
from pathlib import Path

import numpy as np
import pytest

from ddma.tools.probabilistic import (
    IntervalMDPError,
    IntervalMDPModel,
    intervalmdp_available,
    read_bmdp_tool,
    solve_with_intervalmdp,
    write_bmdp_tool,
)
from ddma.tools.probabilistic import intervalmdp as adapter


# ------------------------------------------------------------------- reference
def expectations(model, V, pessimistic):
    """Per pair, the smallest (or largest) mean of V over the allowed distributions: the mass
    left after the lower bounds goes to the successors in order of V, up to their upper bounds
    (order-maximizing distributions, [givan2000bounded])."""
    pair = np.repeat(np.arange(model.n_pairs), np.diff(model.succ_ptr))
    v = V[model.succ]
    order = np.lexsort((v if pessimistic else -v, pair))
    lower, gap = model.lower[order], (model.upper - model.lower)[order]
    before = np.cumsum(gap) - gap
    before -= before[model.succ_ptr[:-1]][pair]
    left = 1 - np.add.reduceat(lower, model.succ_ptr[:-1])
    p = lower + np.clip(left[pair] - before, 0, gap)
    return np.add.reduceat(p * v[order], model.succ_ptr[:-1])


def reference(
    model, reach=(), avoid=(), *, horizon=None, pessimistic=True, maximize=True, policy=None
):
    """The value by plain value iteration in Python: ``horizon`` steps, or until nothing
    changes by 1e-13. ``reach`` None: safety. ``policy``: a pair per state (and step)."""
    n = model.n_states
    safety = reach is None
    fixed = np.zeros(n, bool)
    fixed[list(avoid)] = True
    start = np.ones(n) if safety else np.zeros(n)
    if not safety:
        start[list(reach)] = 1
        fixed[list(reach)] = True
    start[list(avoid)] = 0
    V, k = start, 0
    while horizon is None or k < horizon:
        q = expectations(model, V, pessimistic)
        if policy is not None:
            new = q[policy if policy.ndim == 1 else policy[horizon - 1 - k]]
        else:
            best = np.maximum if maximize else np.minimum
            new = best.reduceat(q, model.pair_ptr[:-1])
        new = np.where(fixed, start, new)
        k += 1
        if horizon is None and np.abs(new - V).max() < 1e-13:
            return new
        V = new
    return V


def random_model(rng, n=12, max_actions=3, density=0.4, floor=0.0):
    """A random interval MDP with 1 to ``max_actions`` actions per state. ``floor``: the lower
    bounds keep this share of a centre distribution (0: many are 0, and a state may be left so
    rarely that an infinite horizon needs millions of iterations)."""
    enabled = np.arange(max_actions) < rng.integers(1, max_actions + 1, n)[:, None]
    p = rng.random((n, max_actions, n)) * (rng.random((n, max_actions, n)) < density)
    p[np.arange(n), :, rng.integers(0, n, n)] += 0.1  # no empty row
    p /= p.sum(axis=2, keepdims=True)
    r = 0.3 * rng.random(p.shape) * (p > 0)
    return IntervalMDPModel.from_dense(np.maximum(p - r, floor * p), np.minimum(p + r, 1), enabled)


def example():
    """The three-state example of [mathiesen2024intervalmdp], Sec. 3.1 (state 2 a sink)."""
    lower = [[[0, 0.1, 0.2], [0.5, 0.3, 0.1]], [[0.1, 0.2, 0.3], [0.2, 0.3, 0.4]]]
    upper = [[[0.5, 0.6, 0.7], [0.7, 0.5, 0.3]], [[0.6, 0.5, 0.4], [0.6, 0.5, 0.4]]]
    sink = [[0, 0, 1], [0, 0, 1]]
    return IntervalMDPModel.from_dense([*lower, sink], [*upper, sink])


def staying_or_going():
    """State 3 can stay for ever (its first action) or go to the goal (state 0): both look
    equally good once the goal is known to be reachable, but only going reaches it."""
    return IntervalMDPModel(
        pair_ptr=[0, 1, 2, 3, 5],
        pair_action=[0, 0, 0, 0, 1],
        succ_ptr=[0, 1, 2, 3, 4, 5],
        succ=[0, 1, 2, 3, 0],
        lower=np.ones(5),
        upper=np.ones(5),
    )


class StandIn:
    """Answers ddma's requests from the files ddma wrote, as the Julia script does.
    ``strategy``: actions to return instead of the best ones."""

    version = "stand-in"

    def __init__(self, strategy=None, check_ends=True):
        self.strategy = strategy
        self.check_ends = check_ends
        self.requests = []

    def ask(self, req):
        self.requests.append(req)
        d, n, m = Path(req["dir"]), req["states"], req["actions"]
        self.colptr = np.fromfile(d / "colptr.bin", "<i8")
        model = IntervalMDPModel(
            np.arange(n + 1) * m,
            np.tile(np.arange(m), n),
            self.colptr,
            np.fromfile(d / "rowval.bin", "<i8"),
            np.fromfile(d / "lower.bin", "<f8"),
            np.fromfile(d / "upper.bin", "<f8"),
        )
        assert model.n_transitions == req["transitions"]
        lo, hi = model.sums()
        assert np.all(lo <= 1) and np.all(hi >= 1)  # the tool's own check, without tolerance
        kw = {
            "horizon": req["horizon"],
            "pessimistic": req["satisfaction"] == "pessimistic",
            "maximize": req["objective"] == "maximize",
        }
        reach = None if req["property"] == "safety" else req["reach"]
        V = reference(model, reach, req["avoid"], **kw)
        V.astype("<f8").tofile(d / "value.bin")
        if req["strategy"]:
            actions = np.asarray(self.strategy, dtype="<i8")
            actions.tofile(d / "strategy.bin")
            policy = np.arange(n) * m + actions
            fixed = reference(model, reach, req["avoid"], policy=policy, **kw)
            if self.check_ends:
                fixed.astype("<f8").tofile(d / "strategy_value.bin")
        return {"iterations": req["horizon"] or 1, "residual": 0.0, "seconds": 0.0}


# ----------------------------------------------------------------------- model
def test_model_from_dense_and_sizes():
    m = example()
    assert (m.n_states, m.n_pairs, m.n_transitions) == (3, 6, 14)
    assert m.pair_states().tolist() == [0, 0, 1, 1, 2, 2]
    assert m.succ[m.succ_ptr[4] : m.succ_ptr[5]].tolist() == [2]
    enabled = [[True, False], [True, True], [False, True]]
    part = IntervalMDPModel.from_dense(np.eye(3)[:, None].repeat(2, 1), np.ones((3, 2, 3)), enabled)
    assert part.pair_ptr.tolist() == [0, 1, 3, 4]
    assert part.pair_action.tolist() == [0, 0, 1, 1]


GOOD = {
    "pair_ptr": [0, 1, 2],
    "pair_action": [0, 0],
    "succ_ptr": [0, 2, 3],
    "succ": [0, 1, 1],
    "lower": [0.2, 0.3, 1.0],
    "upper": [0.7, 0.8, 1.0],
}


@pytest.mark.parametrize(
    "change, message",
    [
        ({"pair_ptr": [0, 0, 2]}, "at least one pair"),
        ({"pair_action": [0]}, "number of pairs"),
        ({"succ_ptr": [0, 3, 3]}, "a successor"),
        ({"succ": [0, 1]}, "number of transitions"),
        ({"succ": [0, 2, 1]}, "not a state"),
        ({"succ": [1, 0, 1]}, "increasing"),
        ({"succ": [1, 1, 1]}, "increasing"),
        ({"succ": [0.0, 1.0, 1.0]}, "integer"),
        ({"lower": [0.8, 0.3, 1.0]}, "0 <= lower"),
        ({"lower": [np.nan, 0.3, 1.0]}, "0 <= lower"),
        ({"upper": [0.3, 0.4, 1.0]}, "no distribution"),
        ({"lower": [0.6, 0.6, 1.0]}, "no distribution"),
    ],
)
def test_model_refuses(change, message):
    IntervalMDPModel(**GOOD)
    with pytest.raises(ValueError, match=message):
        IntervalMDPModel(**{**GOOD, **change})


def test_from_dense_checks_entries_it_does_not_store():
    lower, upper = np.eye(2)[:, None], np.eye(2)[:, None]
    for wrong in (-0.1, np.nan, 0.2):
        bad = lower.copy()
        bad[0, 0, 1] = wrong
        with pytest.raises(ValueError, match="0 <= lower"):
            IntervalMDPModel.from_dense(bad, upper)


def test_model_refuses_a_repeated_action():
    with pytest.raises(ValueError, match="same action"):
        IntervalMDPModel([0, 2], [1, 1], [0, 1, 2], [0, 0], [1, 1], [1, 1])


def test_bmdp_tool_file(tmp_path):
    rng = np.random.default_rng(3)
    m = random_model(rng, max_actions=1)
    write_bmdp_tool(tmp_path / "m.txt", m, terminal=[4, 2])
    back, terminal = read_bmdp_tool(tmp_path / "m.txt")
    assert terminal.tolist() == [2, 4]
    for name in ("pair_ptr", "pair_action", "succ_ptr", "succ", "lower", "upper"):
        assert np.array_equal(getattr(back, name), getattr(m, name)), name
    with pytest.raises(ValueError, match="in every state"):
        write_bmdp_tool(tmp_path / "x.txt", staying_or_going())
    with pytest.raises(ValueError, match="terminal"):
        write_bmdp_tool(tmp_path / "x.txt", m, terminal=[12])
    # a mask means the states where it is True, as in solve_with_intervalmdp
    mask = np.isin(np.arange(m.n_states), [4, 2])
    write_bmdp_tool(tmp_path / "mask.txt", m, terminal=mask)
    assert (tmp_path / "mask.txt").read_text() == (tmp_path / "m.txt").read_text()
    write_bmdp_tool(tmp_path / "set.txt", m, terminal={4, 2})
    assert (tmp_path / "set.txt").read_text() == (tmp_path / "m.txt").read_text()
    with pytest.raises(ValueError, match="one entry per state"):
        write_bmdp_tool(tmp_path / "x.txt", m, terminal=mask[:-1])


# ------------------------------------------------------------------- reference
def test_reference_against_linear_programs():
    from scipy.optimize import linprog

    rng = np.random.default_rng(0)
    m = random_model(rng)
    V = rng.random(m.n_states)
    for pessimistic in (True, False):
        got = expectations(m, V, pessimistic)
        for k in range(m.n_pairs):
            j = slice(m.succ_ptr[k], m.succ_ptr[k + 1])
            c = V[m.succ[j]] if pessimistic else -V[m.succ[j]]
            r = linprog(
                c,
                A_eq=np.ones((1, c.size)),
                b_eq=[1],
                bounds=np.c_[m.lower[j], m.upper[j]],
            )
            assert abs(abs(r.fun) - got[k]) < 1e-9


# --------------------------------------------------------- what ddma sends and reads
CASES = [
    {"reach": [0]},
    {"reach": [0], "avoid": [3, 5]},
    {"avoid": [3, 5]},
]


@pytest.mark.parametrize("problem", CASES, ids=["reach", "reach-avoid", "safety"])
@pytest.mark.parametrize("horizon", [1, 7, None])
def test_padding_keeps_the_value(problem, horizon):
    m = random_model(np.random.default_rng(1))
    assert np.unique(np.diff(m.pair_ptr)).size > 1  # states with different numbers of actions
    for satisfaction in ("pessimistic", "optimistic"):
        for objective in ("maximize", "minimize"):
            s = solve_with_intervalmdp(
                m,
                **problem,
                horizon=horizon,
                satisfaction=satisfaction,
                objective=objective,
                session=StandIn(),
            )
            want = reference(
                m,
                problem.get("reach"),
                problem.get("avoid", ()),
                horizon=horizon,
                pessimistic=satisfaction == "pessimistic",
                maximize=objective == "maximize",
            )
            np.testing.assert_allclose(s.value, want, atol=1e-10)
            open_ended = "lower" if "reach" in problem else "upper"
            assert s.bound == ("exact" if horizon else open_ended)
            assert s.strategy is None


def test_masks_and_numbers_are_the_same():
    m, tool = example(), StandIn()
    solve_with_intervalmdp(m, reach=[2], horizon=2, session=tool)
    solve_with_intervalmdp(m, reach=np.array([False, False, True]), horizon=2, session=tool)
    a, b = tool.requests
    assert a["reach"] == b["reach"] == [2] and a["property"] == "reachability"


def test_strategy_is_given_as_pairs_and_checked():
    m = staying_or_going()
    # state 3 is the only one with two actions; the others repeat theirs
    good = solve_with_intervalmdp(m, reach=[0], strategy=True, session=StandIn([0, 1, 0, 1]))
    assert good.strategy.tolist() == [0, 1, 2, 4]
    assert good.strategy_holds.all() and good.value.tolist() == [1, 0, 0, 1]
    with pytest.warns(RuntimeWarning, match="1 of 4 states"):
        bad = solve_with_intervalmdp(m, reach=[0], strategy=True, session=StandIn([0, 0, 0, 0]))
    assert bad.strategy_holds.tolist() == [True, True, True, False]
    assert bad.value[3] == 1 and bad.strategy_value[3] == 0
    with pytest.warns(RuntimeWarning, match="no convergence"):
        s = solve_with_intervalmdp(
            m, reach=[0], strategy=True, session=StandIn([0, 1, 0, 1], check_ends=False)
        )
    assert s.strategy_holds is None and s.strategy_value is None and s.value[3] == 1


@pytest.mark.parametrize(
    "problem, objective, checked",
    [
        ({"reach": [0]}, "maximize", True),
        ({"reach": [0]}, "minimize", False),
        ({"reach": [0], "avoid": [1]}, "maximize", True),
        ({"reach": [0], "avoid": [1]}, "minimize", False),
        ({"avoid": [0]}, "maximize", False),
        ({"avoid": [0]}, "minimize", True),
    ],
)
def test_which_strategies_can_be_checked(problem, objective, checked):
    kw = {**problem, "objective": objective, "strategy": True}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        s = solve_with_intervalmdp(staying_or_going(), **kw, session=StandIn([0, 0, 0, 0]))
        assert (s.strategy_holds is not None) == checked
        assert s.strategy_value is not None


def slow_or_safe():
    """In state 0, the first action enters state 1 with probability 5e-7 and else stays; the
    second enters it with probability 9e-7 and else goes to state 2, a sink."""
    p = np.zeros((3, 2, 3))
    p[0, 0] = [1 - 5e-7, 5e-7, 0]
    p[0, 1] = [0, 9e-7, 1 - 9e-7]
    p[1, :, 1] = p[2, :, 2] = 1
    return IntervalMDPModel.from_dense(p, p)


def test_interrupted_process_is_stopped(monkeypatch):
    class Proc:
        killed = False

        def kill(self):
            self.killed = True

        def wait(self):
            pass

    def interrupted(self, request):
        raise KeyboardInterrupt

    session = object.__new__(adapter._Session)
    session.proc = Proc()
    monkeypatch.setattr(adapter._jl._Session, "ask", interrupted)
    with pytest.raises(KeyboardInterrupt):
        session.ask({})
    assert session.proc.killed


def test_another_environment_starts_another_process(monkeypatch):
    class Fake:
        def __init__(self):
            self.proc = self
            self.closed = False

        def poll(self):
            return 0 if self.closed else None

        def close(self):
            self.closed = True

    monkeypatch.setattr(adapter, "_SESSION", [])
    monkeypatch.setattr(adapter, "_Session", Fake)
    monkeypatch.setattr(adapter._jl, "_julia", lambda: "julia")
    monkeypatch.setenv("DDMA_INTERVALMDP_PROJECT", "a")
    first = adapter._session()
    assert adapter._session() is first
    monkeypatch.setenv("DDMA_INTERVALMDP_PROJECT", "b")
    assert adapter._session() is not first and first.closed
    monkeypatch.setattr(adapter.subprocess, "run", lambda *a: subprocess.CompletedProcess(a, 0))
    second = adapter._session()
    adapter.setup_intervalmdp(revision="abc")
    assert second.closed and adapter._session() is not second


def test_rounded_rows_are_widened_on_the_safe_side():
    # 0.1 + 0.2 + 0.7 in this order is below 1, and 0.7 + 0.2 + 0.1 too: as equal lower and
    # upper bounds the tool refuses one or the other side of such a row
    p = np.zeros((4, 1, 4))
    p[0, 0] = [0.7, 0.2, 0.1, 0]
    p[1, 0] = [0, 0.4, 0.4, 0.2 + 1e-16]
    p[2, 0, 2] = p[3, 0, 3] = 1
    m = IntervalMDPModel.from_dense(p, p)
    lower, upper, rows = adapter._widen(m)
    assert rows == 2
    assert np.all(lower <= m.lower) and np.all(upper >= m.upper) and upper.max() <= 1
    assert np.abs(lower - m.lower).max() < 2e-12 and np.abs(upper - m.upper).max() < 2e-12
    low, high = (
        solve_with_intervalmdp(m, reach=[3], horizon=5, satisfaction=s, session=StandIn())
        for s in ("pessimistic", "optimistic")
    )
    want = reference(m, [3], horizon=5)
    assert np.all(low.value <= want + 1e-15) and np.all(want <= high.value + 1e-15)
    assert np.all(high.value - low.value < 1e-10) and low.widened == 2


def test_long_rows_are_widened_beyond_the_rounding_of_their_sum():
    n = 200_000
    row = np.full(n, 1 / n)
    m = IntervalMDPModel([0, 1], [0], [0, 1], [0], [1.0], [1.0])
    object.__setattr__(m, "succ_ptr", np.array([0, n]))  # one row, only for _widen
    object.__setattr__(m, "lower", row)
    object.__setattr__(m, "upper", row)
    lower, upper, rows = adapter._widen(m)
    # added one after the other, the least accurate order
    assert rows == 1 and np.cumsum(lower)[-1] <= 1 <= np.cumsum(upper)[-1]


@pytest.mark.parametrize(
    "kw, message",
    [
        ({}, "give reach"),
        ({"reach": [0], "avoid": [0]}, "both reach and avoid"),
        ({"reach": [3]}, "state numbers"),
        ({"reach": [-1]}, "state numbers"),
        ({"reach": [True, False]}, "one entry per state"),
        ({"reach": [0], "horizon": 0}, "horizon"),
        ({"reach": [0], "eps": 0}, "eps"),
        ({"reach": [0], "satisfaction": "max"}, "satisfaction"),
        ({"reach": [0], "objective": "max"}, "objective"),
    ],
)
def test_solve_refuses(kw, message):
    with pytest.raises(ValueError, match=message):
        solve_with_intervalmdp(example(), **kw, session=StandIn())


def test_missing_julia_is_reported(monkeypatch):
    monkeypatch.setattr(adapter._jl, "_julia", lambda: None)
    monkeypatch.setattr(adapter, "_SESSION", [])
    assert not intervalmdp_available()
    with pytest.raises(IntervalMDPError, match="no Julia"):
        solve_with_intervalmdp(example(), reach=[2])
    with pytest.raises(IntervalMDPError, match="no Julia"):
        adapter.setup_intervalmdp()


# ---------------------------------------------------------------- the real tool
def need_tool():
    if not intervalmdp_available():
        if os.environ.get("DDMA_REQUIRE_TOOLS"):
            pytest.fail("IntervalMDP.jl is required here but does not load")
        pytest.skip("needs Julia with IntervalMDP.jl (setup_intervalmdp)")


@pytest.mark.tools
def test_real_tool_documented_example():
    need_tool()
    # printed in the tool's documentation (docstring of solve, RobustValueIteration)
    s = solve_with_intervalmdp(example(), reach=[2], horizon=10, strategy=True)
    np.testing.assert_allclose(s.value, [0.9597716063999999, 0.9710050144, 1.0], atol=1e-12)
    assert s.strategy[:, :2].tolist() == [[0, 3]] * 10
    assert s.strategy_holds.all() and s.iterations == 10


@pytest.mark.tools
@pytest.mark.parametrize("problem", CASES, ids=["reach", "reach-avoid", "safety"])
def test_real_tool_against_reference(problem):
    need_tool()
    rng = np.random.default_rng(7)
    for horizon in (1, 12, None):
        for _ in range(5):
            if horizon is None:
                m = random_model(rng, n=25, density=0.6, floor=0.5)
            else:
                m = random_model(rng, n=25, density=0.2)
            for satisfaction in ("pessimistic", "optimistic"):
                for objective in ("maximize", "minimize"):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)  # own test below
                        s = solve_with_intervalmdp(
                            m,
                            **problem,
                            horizon=horizon,
                            satisfaction=satisfaction,
                            objective=objective,
                            strategy=True,
                            eps=1e-11,
                        )
                    kw = {
                        "horizon": horizon,
                        "pessimistic": satisfaction == "pessimistic",
                        "maximize": objective == "maximize",
                    }
                    args = (m, problem.get("reach"), problem.get("avoid", ()))
                    np.testing.assert_allclose(s.value, reference(*args, **kw), atol=1e-7)
                    # the tool's value of its strategy is the strategy's value
                    np.testing.assert_allclose(
                        s.strategy_value, reference(*args, policy=s.strategy, **kw), atol=1e-7
                    )
                    if horizon is not None:
                        assert s.strategy_holds.all()


@pytest.mark.tools
def test_real_tool_takes_rounded_probabilities():
    need_tool()
    rng = np.random.default_rng(5)
    p = rng.random((40, 2, 40))
    p /= p.sum(axis=2, keepdims=True)
    m = IntervalMDPModel.from_dense(p, p)
    s = solve_with_intervalmdp(m, reach=[0], avoid=[1], horizon=20)
    np.testing.assert_allclose(s.value, reference(m, [0], [1], horizon=20), atol=1e-9)
    assert s.widened > 0


@pytest.mark.tools
def test_real_tool_strategy_that_stays_for_ever():
    need_tool()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        s = solve_with_intervalmdp(staying_or_going(), reach=[0], strategy=True)
    print("strategy", s.strategy, "holds", s.strategy_holds, "version", s.tool_version)
    assert s.value.tolist() == [1, 0, 0, 1]
    # release 0.7.0 returns "stay" in state 3; either way ddma's check must tell the truth
    assert bool(s.strategy_holds[3]) == (s.strategy[3] == 4)
    assert bool(caught) == (not s.strategy_holds.all())


@pytest.mark.tools
def test_no_check_where_the_cut_off_hides_a_failure():
    need_tool()
    m = slow_or_safe()
    s = solve_with_intervalmdp(m, avoid=[1], strategy=True)
    # the tool's own second computation agrees with the first, yet this action is never safe
    assert s.strategy[0] == 0 and abs(s.strategy_value[0] - s.value[0]) < 1e-9
    assert s.strategy_holds is None and s.bound == "upper"
    long = solve_with_intervalmdp(m, avoid=[1], horizon=10, strategy=True)
    assert long.strategy[0, 0] == 1 and long.strategy_holds.all()


@pytest.mark.tools
def test_real_tool_reports_errors_and_goes_on():
    need_tool()
    slow = IntervalMDPModel.from_dense(
        [[[0.99, 0.01]], [[0, 1]]],
        [[[0.99, 0.01]], [[0, 1]]],
    )
    with pytest.raises(IntervalMDPError, match="no convergence within 5"):
        solve_with_intervalmdp(slow, reach=[1], max_iterations=5)
    s = solve_with_intervalmdp(slow, reach=[1], eps=1e-3)
    # cut off early: far below the true value 1, although the last change is below eps
    assert s.residual < 1e-3 and s.value[0] < 0.95 and s.bound == "lower"


@pytest.mark.tools
def test_real_tool_reads_the_bmdp_tool_file(tmp_path):
    need_tool()
    # positive lower bounds: the tool's reader fails on a lower bound of 0
    m = random_model(np.random.default_rng(2), max_actions=1, floor=0.5)
    write_bmdp_tool(tmp_path / "m.txt", m, terminal=[0])
    code = (
        "using IntervalMDP, IntervalMDP.Data; mdp, goal = read_bmdp_tool_file(ARGS[1]); "
        "spec = Specification(FiniteTimeReachability(goal, 9), Pessimistic, Maximize); "
        "foreach(println, value_function(solve(VerificationProblem(mdp, spec))))"
    )
    exe = adapter._jl._julia()
    out = subprocess.run(
        [exe, "--startup-file=no", *adapter._project_args(), "-e", code, str(tmp_path / "m.txt")],
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr[-2000:]
    got = np.array(out.stdout.split(), float)
    np.testing.assert_allclose(got, reference(m, [0], horizon=9), atol=1e-12)
