"""PRISM as an outside tool (ddma.tools.probabilistic.prism).

The tests without a mark need no PRISM: file formats, input checks and the parsing of PRISM's
answers (with a small stand-in program). Those marked ``tools`` run the real PRISM
(.github/workflows/outside-tools-prism.yml) against values printed in PRISM's manual and
against an independent robust value iteration written here."""

from __future__ import annotations

import os
import stat
import sys

import numpy as np
import pytest
import test_noisy_readings as rooms
from test_stochastic_synthesis import on_labels

from ddma.core import IntervalReadings, MarkovTransitions, ReadingModel
from ddma.synthesis.noisy_readings import reach_avoid_plan, safety_plan
from ddma.synthesis.stochastic import automaton_probability
from ddma.tools.probabilistic import from_interval_model, prism
from ddma.tools.probabilistic.models import IntervalMDPModel


# ------------------------------------------------------------------------------ models
def build(rows):
    """A model from ``rows[s] = [{successor: (lower, upper) or p}, ...]``."""
    pair_ptr, succ_ptr, succ, lo, up, act = [0], [0], [], [], [], []
    for pairs in rows:
        for k, row in enumerate(pairs):
            for t in sorted(row):
                a, b = row[t] if isinstance(row[t], tuple) else (row[t], row[t])
                succ.append(t)
                lo.append(a)
                up.append(b)
            succ_ptr.append(len(succ))
            act.append(k)
        pair_ptr.append(len(succ_ptr) - 1)
    return IntervalMDPModel(
        pair_ptr=np.array(pair_ptr),
        pair_action=np.array(act),
        succ_ptr=np.array(succ_ptr),
        succ=np.array(succ),
        lower=np.array(lo, float),
        upper=np.array(up, float),
    )


# the interval MDP "routes" of PRISM's manual, "Uncertain models": 0 start, 1 slow road,
# 2 goal, 3 crash; choice 0 of state 0 is "fast", choice 1 "slow"
ROUTES = [
    [{2: (0.7, 0.9), 3: (0.1, 0.3)}, {1: 1.0}],
    [{2: 0.8, 3: 0.2}],
    [{2: 1.0}],
    [{3: 1.0}],
]
ROUTES_LABELS = {"goal": [2], "crash": [3]}


def random_model(rng, n=12, n_pairs=3, n_succ=4, width=0.3):
    """Random interval MDP with positive lower bounds; states n-2 and n-1 are absorbing."""
    rows = []
    for _ in range(n - 2):
        pairs = []
        for _ in range(int(rng.integers(1, n_pairs + 1))):
            t = rng.choice(n, n_succ, replace=False)
            p = 0.02 + rng.dirichlet(np.ones(n_succ)) * (1 - 0.02 * n_succ)
            lo = np.maximum(p - width * rng.random(n_succ), 0.01)
            up = np.minimum(p + width * rng.random(n_succ), 1.0)
            pairs.append({int(a): (float(b), float(c)) for a, b, c in zip(t, lo, up)})
        rows.append(pairs)
    return build([*rows, [{n - 2: 1.0}], [{n - 1: 1.0}]])


# ------------------------------------------------- an independent robust value iteration
def worst_row(lo, up, v, best):
    """Extreme expectation of ``v`` over the interval row: start from the lower bounds and
    hand the rest out in the order of ``v`` (Givan, Leach, Dean 2000)."""
    p = lo.copy()
    left = 1.0 - lo.sum()
    for i in np.argsort(-v if best else v, kind="stable"):
        d = min(left, up[i] - lo[i])
        p[i] += d
        left -= d
    return float(p @ v)


def robust_reach(m, target, avoid=(), *, best=False, maximise=True, steps=None):
    """Extreme probability to reach ``target`` before ``avoid``, per state, from below."""
    n = m.pair_ptr.size - 1
    v = np.zeros(n)
    v[list(target)] = 1.0
    fixed = set(target) | set(avoid)
    for _ in range(steps if steps is not None else 100_000):
        w = v.copy()
        for s in range(n):
            if s in fixed:
                continue
            q = []
            for j in range(m.pair_ptr[s], m.pair_ptr[s + 1]):
                i = slice(m.succ_ptr[j], m.succ_ptr[j + 1])
                q.append(worst_row(m.lower[i], m.upper[i], v[m.succ[i]], best))
            w[s] = max(q) if maximise else min(q)
        done = steps is None and np.abs(w - v).max() < 1e-13
        v = w
        if done:
            break
    return v


def end_component_states(m, inside, must):
    """States of the maximal end components within ``inside`` that meet ``must`` (support
    graph; all lower bounds positive)."""
    n = m.pair_ptr.size - 1
    parts, good = [set(inside)], set()
    while parts:
        c = parts.pop()
        # largest subset whose states keep a pair that stays inside
        while True:
            keep = {
                s
                for s in c
                if any(
                    set(m.succ[m.succ_ptr[j] : m.succ_ptr[j + 1]].tolist()) <= c
                    for j in range(m.pair_ptr[s], m.pair_ptr[s + 1])
                )
            }
            if keep == c:
                break
            c = keep
        if not c:
            continue
        reach = np.eye(n, dtype=bool)
        for s in c:
            for j in range(m.pair_ptr[s], m.pair_ptr[s + 1]):
                t = m.succ[m.succ_ptr[j] : m.succ_ptr[j + 1]]
                if set(t.tolist()) <= c:
                    reach[s, t] = True
        for k in c:
            reach |= np.outer(reach[:, k], reach[k])
        comps = {frozenset(t for t in c if reach[s, t] and reach[t, s]) for s in c}
        if len(comps) == 1:
            good |= c if c & set(must) else set()
        else:
            parts += [set(x) for x in comps]
    return sorted(good)


# ---------------------------------------------------------------------- files, no PRISM
def test_files_of_the_manual_example(tmp_path):
    files = prism.write_model(
        build(ROUTES), tmp_path / "m", ROUTES_LABELS, initial=0, pair_rewards=[1, 0, 2, 0, 0]
    )
    assert [f.name for f in files] == ["m.tra", "m.lab", "m.trew"]
    assert files[0].read_text().splitlines() == [
        "# Transitions (IMDP)",
        "4 5 7",
        "0 0 2 [0.7,0.9]",
        "0 0 3 [0.1,0.3]",
        "0 1 1 [1.0,1.0]",
        "1 0 2 [0.8,0.8]",
        "1 0 3 [0.2,0.2]",
        "2 0 2 [1.0,1.0]",
        "3 0 3 [1.0,1.0]",
    ]
    assert files[1].read_text().splitlines() == [
        "# Labels",
        '0="init" 1="deadlock" 2="goal" 3="crash"',
        "0: 0",
        "2: 2",
        "3: 3",
    ]
    assert files[2].read_text().splitlines() == [
        '# Reward structure "r"',
        "# Transition rewards",
        "4 5 4",
        "0 0 2 1.0",
        "0 0 3 1.0",
        "1 0 2 2.0",
        "1 0 3 2.0",
    ]


@pytest.mark.parametrize("width", [0.0, 0.3])
def test_round_trip(tmp_path, width):
    m = random_model(np.random.default_rng(3), width=width)
    if width == 0:
        m = build([[{0: 0.1, 1: 0.9}, {1: 1.0}], [{0: 1 / 3, 1: 2 / 3}]])
    n = m.pair_ptr.size - 1
    mask = np.arange(n) % 2 == 0
    prism.write_model(m, tmp_path / "m", {"even": mask, "none": []}, initial=1)
    r, labels, initial = prism.read_model(tmp_path / "m")
    for name in ("pair_ptr", "pair_action", "succ_ptr", "succ", "lower", "upper"):
        np.testing.assert_array_equal(getattr(r, name), getattr(m, name), err_msg=name)
    np.testing.assert_array_equal(labels["even"], mask)
    assert not labels["none"].any()
    assert initial.tolist() == [1]


def test_chain_round_trip_and_state_rewards(tmp_path):
    m = build([[{0: 0.5, 1: 0.5}], [{1: 1.0}]])
    files = prism.write_model(m, tmp_path / "c", chain=True, state_rewards=[1.5, 0])
    assert files[0].read_text().splitlines()[:3] == ["# Transitions (DTMC)", "2 3", "0 0 0.5"]
    assert files[2].read_text().splitlines()[-2:] == ["2 1", "0 1.5"]
    r, _, _ = prism.read_model(tmp_path / "c")
    np.testing.assert_array_equal(r.lower, m.lower)
    with pytest.raises(ValueError, match="one pair per state"):
        prism.write_model(build(ROUTES), tmp_path / "x", chain=True)


def test_impossible_transitions_are_left_out(tmp_path):
    m = build([[{0: 0.0, 1: 1.0}], [{1: 1.0}]])
    text = prism.write_model(m, tmp_path / "m")[0].read_text()
    assert text.splitlines()[1:] == ["2 2 2", "0 0 1 1.0", "1 0 1 1.0"]


def test_refused_inputs(tmp_path):
    routes = build(ROUTES)
    with pytest.raises(ValueError, match="two words"):
        prism.check(routes, 'Pmax=? [ F "goal" ]', ROUTES_LABELS)
    with pytest.raises(ValueError, match="two words"):
        prism.check(routes, 'R{"r"}min=? [ F "goal" ]', ROUTES_LABELS)
    with pytest.raises(ValueError, match="no strategy"):
        prism.check(build([[{0: 1.0}]]), "Pminmin=? [ F true ]", chain=True)
    with pytest.raises(ValueError, match="long-run"):
        prism.check(build([[{0: 1.0}]]), "S=? [ true ]", chain=True, method="interval")
    for prop in ('Pmaxmin=? [ F P>=0.5 [ X "goal" ] ]', 'filter(max, Pmaxmin=? [ F "goal" ])'):
        with pytest.raises(ValueError, match="single P or R"):
            prism.check(routes, prop, ROUTES_LABELS, strategy=True)
    with pytest.raises(ValueError, match="lower step bounds"):
        prism.check(routes, 'Pmaxmin=? [ F>=2 "goal" ]', ROUTES_LABELS, strategy=True)
    with pytest.raises(ValueError, match="interval iteration"):
        prism.check(routes, 'Pmaxmin=? [ F "goal" ]', ROUTES_LABELS, method="interval")
    zero = build([[{0: (0.0, 1.0), 1: (0.0, 1.0)}], [{1: 1.0}]])
    with pytest.raises(ValueError, match="lower bound 0"):
        prism.check(zero, 'Pmaxmin=? [ F "goal" ]', {"goal": [1]})
    with pytest.raises(ValueError, match="label name"):
        prism.write_model(routes, tmp_path / "m", {"init": [0]})
    with pytest.raises(ValueError, match="out of range"):
        prism.write_model(routes, tmp_path / "m", {"goal": [4]})


STAND_IN = """#!{python}
import sys
a = sys.argv[1:]
if a == ["-version"]:
    print("PRISM version 4.12")
    sys.exit()
if "bad" in a[a.index("-pf") + 1]:
    print("\\nError: Unknown label.")
    sys.exit(1)
open(a[a.index("-exportvector") + 1], "w").write("0.8\\n0.8\\n1.0\\nInfinity\\n")
if "-exportstrat" in a:
    f = a[a.index("-exportstrat") + 1].split(":")[0]
    open(f, "w").write("0=1\\n1=0\\n" if "F" in a[a.index("-pf") + 1] else "0,1=1\\n1,0=0\\n")
    if "G" in a[a.index("-pf") + 1]:  # an automaton that remembers a visit to state 2
        states = "# States\\n(_da,x)\\n0:(1,0)\\n1:(1,1)\\n2:(0,2)\\n3:(1,3)\\n4:(0,3)\\n"
        open(a[a.index("-exportprodstates") + 1], "w").write(states)
        moves = "# Transitions (IMDP)\\n5 2 2\\n0 0 2 [0.1,1]\\n2 0 4 [1,1]\\n"
        open(a[a.index("-exportprodtrans") + 1], "w").write(moves)
print("Warning: a warning")
"""


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    if sys.platform == "win32":
        pytest.skip("needs a shebang")
    p = tmp_path / "prism"
    p.write_text(STAND_IN.format(python=sys.executable))
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("DDMA_PRISM_BIN", str(tmp_path))


def test_answers_are_parsed(stand_in):
    m = build(ROUTES)
    assert prism.prism_version() == "4.12"
    r = prism.check(m, 'Pmaxmin=? [ F "goal" ]', ROUTES_LABELS, strategy=True)
    np.testing.assert_array_equal(r.values, [0.8, 0.8, 1.0, np.inf])
    assert r.value == 0.8 and not r.bracketed and r.warnings == ["Warning: a warning"]
    # choice 1 of state 0 is pair 1, choice 0 of state 1 is pair 2
    assert r.strategy.pair_of_state(4).tolist() == [1, 2, -1, -1]
    r = prism.check(m, 'Pmaxmin=? [ G "goal" ]', ROUTES_LABELS, strategy=True)
    g = r.strategy
    assert g.kind == "automaton" and g.memory.tolist() == [1, 0]
    assert g.first_memory(0) == 1 and g.first_memory(2) == 0
    assert g.next_memory(1, 2) == 0 and g.next_memory(0, 3) == 0
    assert g.pair_at(0, 1) == 1 and g.pair_at(0, 0) == -1
    with pytest.raises(ValueError, match="memory"):
        r.strategy.pair_of_state(4)
    with pytest.raises(prism.PrismError, match="Unknown label"):
        prism.check(m, 'Pmaxmin=? [ F "bad" ]', ROUTES_LABELS)


def test_missing_program(monkeypatch, tmp_path):
    monkeypatch.setenv("DDMA_PRISM_BIN", str(tmp_path / "nothing"))
    assert prism.prism_binary() is None
    with pytest.raises(RuntimeError, match="DDMA_PRISM_BIN"):
        prism.check(build(ROUTES), 'Pmaxmin=? [ F "goal" ]', ROUTES_LABELS)


def test_reference_value_iteration_on_the_manual_example():
    m = build(ROUTES)
    np.testing.assert_allclose(robust_reach(m, [2]), [0.8, 0.8, 1, 0])
    np.testing.assert_allclose(robust_reach(m, [2], best=True), [0.9, 0.8, 1, 0])
    assert end_component_states(m, range(4), [2]) == [2]


# --------------------------------------------------------------------------- real PRISM
@pytest.fixture
def real():
    if prism.prism_binary() is None:
        if os.environ.get("DDMA_REQUIRE_TOOLS"):
            pytest.fail("PRISM not found")
        pytest.skip("PRISM not installed")


@pytest.mark.tools
def test_manual_routes(real):
    """PRISM's manual, "Uncertain models": Pmaxmin = 0.8 by the slow road, Pmaxmax = 0.9 by
    the fast one."""
    m = build(ROUTES)
    for prop, value, pair in (("Pmaxmin", 0.8, 1), ("Pmaxmax", 0.9, 0)):
        r = prism.check(m, f'{prop}=? [ F "goal" ]', ROUTES_LABELS, strategy=True)
        assert r.value == pytest.approx(value, abs=1e-9)
        assert r.strategy.pair_of_state(4)[0] == pair
    r = prism.check(m, 'P>=0.75 [ F "goal" ]', ROUTES_LABELS)
    assert r.values.dtype == bool and not r.values[0]


@pytest.mark.tools
def test_robust_reach_avoid_against_ddma(real):
    rng = np.random.default_rng(5)
    for _ in range(2):
        m = random_model(rng)
        labels = {"goal": [10], "bad": [11, 3]}
        for word, best, maximise in (
            ("maxmin", False, True),
            ("maxmax", True, True),
            ("minmin", False, False),
            ("minmax", True, False),
        ):
            ref = robust_reach(m, [10], [11, 3], best=best, maximise=maximise)
            r = prism.check(m, f'P{word}=? [ !"bad" U "goal" ]', labels, epsilon=1e-12)
            np.testing.assert_allclose(r.values, ref, atol=1e-8, err_msg=word)
            ref = robust_reach(m, [10], [11, 3], best=best, maximise=maximise, steps=4)
            r = prism.check(m, f'P{word}=? [ !"bad" U<=4 "goal" ]', labels)
            np.testing.assert_allclose(r.values, ref, atol=1e-12, err_msg=word)


@pytest.mark.tools
def test_strategies_reach_their_value(real):
    """The model restricted to PRISM's strategy has the value PRISM reports."""
    m = random_model(np.random.default_rng(8))
    labels = {"goal": [10], "bad": [11]}
    r = prism.check(m, 'Pmaxmin=? [ !"bad" U "goal" ]', labels, strategy=True, epsilon=1e-12)
    pair = r.strategy.pair_of_state(12)
    pair = np.where(pair < 0, m.pair_ptr[:-1], pair)
    rows = []
    for j in pair:
        i = slice(m.succ_ptr[j], m.succ_ptr[j + 1])
        rows.append([dict(zip(m.succ[i].tolist(), zip(m.lower[i], m.upper[i])))])
    np.testing.assert_allclose(robust_reach(build(rows), [10], [11]), r.values, atol=1e-8)
    # step-bounded: the memory counts the steps taken
    k = 3
    r = prism.check(m, f'Pmaxmin=? [ !"bad" U<={k} "goal" ]', labels, strategy=True)
    v = np.zeros(12)
    v[10] = 1.0
    assert r.strategy.kind == "steps"
    for t in reversed(range(k)):
        w = v.copy()
        for s in range(10):
            j = r.strategy.pair_at(s, t)
            i = slice(m.succ_ptr[j], m.succ_ptr[j + 1])
            w[s] = worst_row(m.lower[i], m.upper[i], v[m.succ[i]], False)
        v = w
    np.testing.assert_allclose(v, r.values, atol=1e-12)


@pytest.mark.tools
def test_temporal_logic_on_interval_models(real):
    """G F and F G against end components plus robust reachability."""
    for seed in (13, 87):
        m = random_model(np.random.default_rng(seed), n=10, n_succ=2)
        h = [2, 5, 8]
        labels = {"h": h}
        for formula, good in (
            ("G F", end_component_states(m, range(10), h)),
            ("F G", end_component_states(m, h, h)),
        ):
            ref = robust_reach(m, good) if good else np.zeros(10)
            r = prism.check(m, f'Pmaxmin=? [ {formula} "h" ]', labels, strategy=True, epsilon=1e-12)
            np.testing.assert_allclose(r.values, ref, atol=1e-8, err_msg=formula)
            assert r.strategy.kind == "automaton"
            if seed == 87:  # an example where neither value is only 0 or 1
                assert len(good) > 1 and ((ref > 0.01) & (ref < 0.99)).any()


def follow(m, strategy, marks):
    """The interval chain of the runs under ``strategy``: its states are (state, memory,
    marked states seen so far). Returns the model and its list of states; the first ones are
    the starts, one per state of ``m``. A state where the strategy fixes nothing loops."""
    nodes, index, rows = [], {}, []

    def node(s, memory, seen):
        key = (s, memory, seen | ({s} & marks))
        if key not in index:
            index[key] = len(nodes)
            nodes.append(key)
        return index[key]

    for s in range(m.n_states):
        node(s, strategy.first_memory(s), frozenset())
    while len(rows) < len(nodes):
        s, memory, seen = nodes[len(rows)]
        j = strategy.pair_at(s, memory)
        if j < 0:
            rows.append([{len(rows): 1.0}])
            continue
        row = {}
        for i in range(m.succ_ptr[j], m.succ_ptr[j + 1]):
            t = int(m.succ[i])
            row[node(t, strategy.next_memory(memory, t), seen)] = (m.lower[i], m.upper[i])
        rows.append([row])
    return build(rows), nodes


@pytest.mark.tools
@pytest.mark.parametrize("formula", ['(F "a") & (F "b")', '(G F "a") & (F "b")'])
@pytest.mark.parametrize("seed", [18, 27])
def test_strategies_with_automaton_memory_can_be_run(real, formula, seed):
    """Following first_memory, pair_at and next_memory gives the value PRISM reports, in the
    worst case over the intervals. The first formula takes PRISM's path for co-safe formulas,
    the second the general one."""
    a, b = 2, 5
    m = random_model(np.random.default_rng(seed), n=9, n_succ=2)
    r = prism.check(
        m, f"Pmaxmin=? [ {formula} ]", {"a": [a], "b": [b]}, strategy=True, epsilon=1e-12
    )
    assert r.strategy.kind == "automaton" and np.unique(r.strategy.memory).size > 1
    run, nodes = follow(m, r.strategy, frozenset({a, b}))
    if "G" in formula:
        end = end_component_states(
            run, range(len(nodes)), [i for i, (s, _, _) in enumerate(nodes) if s == a]
        )
        good = [i for i in end if b in nodes[i][2]]
    else:
        good = [i for i, (_, _, seen) in enumerate(nodes) if seen == {a, b}]
    assert ((r.values > 0.01) & (r.values < 0.99)).any()
    np.testing.assert_allclose(robust_reach(run, good)[: m.n_states], r.values, atol=1e-8)


@pytest.mark.tools
@pytest.mark.parametrize(
    "formula, acceptance",
    [
        ('(G F "p0") & (G F "p1")', "Inf(0) & Inf(1)"),
        ('(F G !"p0") & (G F "p1")', "Fin(0) & Inf(1)"),
        ('(F G !"p0") | (G F "p1")', "Fin(0) | Inf(1)"),
    ],
)
def test_temporal_logic_against_ddma(real, formula, acceptance):
    """ddma's own solver (R-0103) finds PRISM's values on interval models with positive lower
    bounds."""
    rng = np.random.default_rng(3)
    between = 0
    for _ in range(4):
        m = random_model(rng, n=10, n_pairs=2, n_succ=3)
        # the end 8 is lost and the end 9 is won for each of the three goals
        both = [8, 9] if acceptance == "Inf(0) & Inf(1)" else [8]
        sets = {
            "p0": [*rng.choice(8, 2, replace=False), *both],
            "p1": [*rng.choice(8, 2, replace=False), 9],
        }
        labels = {a: np.isin(np.arange(10), v) for a, v in sets.items()}
        r = automaton_probability(from_interval_model(m), on_labels(acceptance, 2), labels)
        np.testing.assert_allclose(r.limit, r.lower, atol=1e-9)
        s = prism.check(m, f"Pmaxmin=? [ {formula} ]", sets, epsilon=1e-12)
        np.testing.assert_allclose(s.values, r.lower, atol=1e-7)
        between += np.sum((r.lower > 0.01) & (r.lower < 0.99))
    assert between > 5


@pytest.mark.tools
def test_interval_chain_and_point_intervals(real):
    chain = build([[{1: (0.3, 0.6), 2: (0.4, 0.7)}], [{1: 1.0}], [{2: 1.0}]])
    for word, value in (("min", 0.3), ("max", 0.6)):
        r = prism.check(chain, f'P{word}=? [ F "g" ]', {"g": [1]}, chain=True)
        np.testing.assert_allclose(r.values, [value, 1, 0], atol=1e-12)
    # the robust query keeps working when all intervals shrink to points
    point = build([[{2: 0.75, 3: 0.25}, {1: 1.0}], *ROUTES[1:]])
    r = prism.check(point, 'Pmaxmin=? [ F "goal" ]', ROUTES_LABELS)
    assert r.value == pytest.approx(0.8, abs=1e-9)


@pytest.mark.tools
def test_ordinary_models_rewards_and_interval_iteration(real):
    """Gambler's ruin with p = 1/2 on 0..6: ruin-free probability i/6, expected duration
    i(6-i) (they solve v_i = (v_{i-1} + v_{i+1})/2, plus 1 for the duration); as a chain and as
    a one-choice MDP."""
    n = 7
    rows = [[{0: 1.0}], *[[{i - 1: 0.5, i + 1: 0.5}] for i in range(1, n - 1)], [{n - 1: 1.0}]]
    m = build(rows)
    i = np.arange(n)
    labels = {"win": [n - 1], "end": [0, n - 1]}
    for chain, w in ((True, ""), (False, "max")):
        method = "interval"
        r = prism.check(
            m, f'P{w}=? [ F "win" ]', labels, chain=chain, initial=3, method=method, epsilon=1e-9
        )
        np.testing.assert_allclose(r.values, i / (n - 1), atol=1e-8)
        assert r.bracketed and r.value == pytest.approx(0.5, abs=1e-8)
        r = prism.check(
            m, f'R{w}=? [ F "end" ]', labels, chain=chain, state_rewards=np.ones(n), epsilon=1e-12
        )
        np.testing.assert_allclose(r.values, i * (n - 1 - i), atol=1e-7)
    r = prism.check(m, 'Rmin=? [ F "end" ]', labels, pair_rewards=np.ones(n), epsilon=1e-12)
    np.testing.assert_allclose(r.values, i * (n - 1 - i), atol=1e-7)


def two_sided_chain(n):
    """From the middle state 0, two arms of n states; each step goes one state out or back to
    the middle, with probability 1/2 each; the last state of each arm is absorbing. By
    symmetry either end is reached with probability 1/2. (Two-sided form of the chain of
    Baier et al. 2017, Fig. 2, on which the usual stopping test fails.)"""
    rows = [[{1: 0.5, n + 1: 0.5}]]
    for arm in (0, n):
        rows += [[{0: 0.5, arm + i + 1: 0.5}] for i in range(1, n)] + [[{arm + n: 1.0}]]
    return build(rows), {"end": [n]}


@pytest.mark.tools
def test_stopping_test_and_interval_iteration(real):
    m, labels = two_sided_chain(20)
    # Baier et al. 2017, Sec. 1: "around 0.1943" from PRISM on a 41-state example, true 0.5
    r = prism.check(m, 'Pmax=? [ F "end" ]', labels, method="value", max_iterations=10**7)
    print("value iteration on the 41-state chain:", r.value, "true value: 0.5")
    assert not r.bracketed and r.value == pytest.approx(0.1943, abs=1e-3)
    m, labels = two_sided_chain(8)
    r = prism.check(m, 'Pmax=? [ F "end" ]', labels, method="interval", max_iterations=10**6)
    assert r.bracketed and r.value == pytest.approx(0.5, abs=1e-5)


@pytest.mark.tools
def test_prism_refuses_zero_lower_bounds(real, monkeypatch):
    """The limit this module reports up front is PRISM's own: when it is lifted, this test
    fails and the check can go."""
    zero = build([[{0: (0.0, 1.0), 1: (0.0, 1.0)}], [{1: 1.0}]])
    monkeypatch.setattr(prism, "_zero_lower", lambda model: np.zeros(0, int))
    for prop in ('Pmaxmin=? [ F "goal" ]', 'Pmaxmin=? [ F<=3 "goal" ]'):
        with pytest.raises(prism.PrismError, match="lower bound of 0"):
            prism.check(zero, prop, {"goal": [1]})


@pytest.mark.tools
def test_rows_that_miss_one_by_rounding(real):
    """0.7 + 0.2 + 0.1 is not 1 in doubles; PRISM takes such rows, point or interval."""
    assert 0.7 + 0.2 + 0.1 != 1
    row = {0: 0.7, 1: 0.2, 2: 0.1}
    for other in (0.5, (0.4, 0.6)):
        m = build([[row], [{1: other, 2: other}], [{2: 1.0}]])
        r = prism.check(m, f'P{"max" if other == 0.5 else "maxmin"}=? [ F<=1 "g" ]', {"g": [2]})
        np.testing.assert_allclose(r.values, [0.1, 0.5 if other == 0.5 else 0.4, 1], atol=1e-12)


@pytest.mark.tools
def test_errors_of_prism_are_raised(real):
    with pytest.raises(prism.PrismError):
        prism.check(build(ROUTES), 'Pmaxmin=? [ F "nowhere" ]', ROUTES_LABELS)


# -------------------------------------------------------------------- noisy readings
def test_noisy_readings_written_out_per_step():
    """Two rooms, one look and one exit: 0 draws the start, 1 and 2 are the ends."""
    m = rooms.two_rooms()
    won, lost, zero = np.array(rooms.TARGET), np.zeros(4, bool), np.zeros(4)
    rows, seen = prism._unfolded(m, won, lost, zero, 2, rooms.law(0.7))
    assert rows[1:3] == [(1, 0, [(1, 1.0)]), (2, 0, [(2, 1.0)])]
    assert dict(rows[0][2]) == pytest.approx({3: 0.7, 4: 0.3})
    assert seen[3] == seen[4]  # the room is hidden
    start_in_a = {k: dict(row) for s, k, row in rows if s == 3}
    assert start_in_a[rooms.EXIT_A] == {1: 1.0} and set(start_in_a[rooms.LOOK]) == {5, 6}
    assert start_in_a[rooms.LOOK][5] == pytest.approx(0.85) and seen[5] != seen[6]
    assert all(sum(p for _, p in row) == pytest.approx(1) for _, _, row in rows)


def test_noisy_readings_wrong_use():
    m = rooms.two_rooms()
    with pytest.raises(ValueError, match="exact"):
        prism.check_readings(rooms.two_rooms(0.8, 0.9), 2, rooms.law(0.7), target=rooms.TARGET)
    with pytest.raises(ValueError, match="either"):
        prism.check_readings(m, 2, rooms.law(0.7))
    with pytest.raises(ValueError, match="horizon"):
        prism.check_readings(m, None, rooms.law(0.7), target=rooms.TARGET)
    with pytest.raises(ValueError, match="start"):
        prism.check_readings(m, 2, [0.5, 0.5], target=rooms.TARGET)
    with pytest.raises(ValueError, match="mask"):
        prism.check_readings(m, 2, rooms.law(0.7), target=[2])


@pytest.mark.tools
@pytest.mark.parametrize("steps, value", [(0, 0), (1, 0.7), (2, 0.85), (3, 0.901)])
def test_two_rooms_in_prism(real, steps, value):
    r = prism.check_readings(rooms.two_rooms(), steps, rooms.law(0.7), target=rooms.TARGET)
    assert r.lower == pytest.approx(value, abs=1e-6) and r.upper == pytest.approx(value, abs=1e-5)


@pytest.mark.tools
def test_upper_bound_of_a_rare_event(real):
    """9e-7 per step for 30 steps: PRISM stops after the first sweep and prints [0, 0]."""
    move = MarkovTransitions.from_dense([[[1 - 9e-7, 9e-7]], [[0, 1]]])
    m = ReadingModel(move, IntervalReadings(np.ones((2, 1))))
    r = prism.check_readings(m, 30, [1, 0], target=[False, True])
    ours = reach_avoid_plan(m, [False, True], None, 30, [1, 0]).average
    assert ours == pytest.approx(2.7e-5, rel=1e-3) and r.lower <= ours <= r.upper


@pytest.mark.tools
@pytest.mark.parametrize("kind", [0, 2, 3])
def test_best_plans_against_prism(real, kind):
    """PRISM's bounds contain the best average that ddma found, on random models."""
    rng = np.random.default_rng(kind)
    m, start = rooms.random_model(rng, **rooms.KINDS[kind]), rng.dirichlet(np.ones(3))
    safe, target, avoid = np.array([1, 1, 0], bool), np.array([0, 0, 1], bool), [0, 1, 0]
    ours = safety_plan(m, safe, 3, start)
    r = prism.check_readings(m, 3, start, safe=safe)
    assert ours.best and r.lower - 1e-6 <= ours.average <= r.upper + 1e-6
    assert r.upper - r.lower < 0.01
    ours = reach_avoid_plan(m, target, np.array(avoid, bool), 3, start)
    r = prism.check_readings(m, 3, start, target=target, avoid=avoid)
    assert ours.best and r.lower - 1e-6 <= ours.average <= r.upper + 1e-6
    assert r.upper - r.lower < 0.01
