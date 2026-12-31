"""Tests for ddma.methods.pwa_control (Yordanov et al. 2012 / Belta et al. 2017, Ch. 9)."""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("scipy")

from ddma.core import Box, read_hoa  # noqa: E402
from ddma.core.geometry.polytope import Polytope  # noqa: E402
from ddma.methods.pwa_control import PWASystem, control_abstraction, synthesize  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "reproductions" / "data" / "yordanov2012"


def _hoa(text, tmp_path, name="a.hoa"):
    p = tmp_path / name
    p.write_text(text)
    return read_hoa(p)


def test_example_6_1_word():
    """Book Example 6.1: x(0) = 5 gives the word 1 1 1 2 3 1 2 3 2 3 2."""
    regions = [Polytope.from_box(Box([a], [b])) for a, b in [(1, 25), (25, 60), (60, 100)]]
    S = PWASystem(regions, [[[2.0]], [[1.5]], [[-0.5]]], [[0.0]], [[1.0], [25.0], [60.0]],
                  U=Box([0.0], [0.0]))  # fmt: skip
    x = np.array([[5.0]])
    word = []
    for _ in range(11):
        word.append(int(S.region_of(x)[0]) + 1)
        x = S.step(x, [[0.0]])
    assert word == [1, 1, 1, 2, 3, 1, 2, 3, 2, 3, 2]


def test_example_6_2_trajectory():
    """Book Example 6.2: from [7.7, 2.5] the word is 3 1 1 1 2 Out and x(5) = [0.5489,
    1.2808] (the mode of the fourth region, never visited, follows by elimination)."""
    hull = Polytope.from_vertices([[1, 0], [8, 1], [7, 6], [3, 8], [0, 3]])
    h1 = Polytope([[1.0, -2.0]], [-1.0])  # x1 - 2 x2 <= -1 (above the first line)
    h2 = Polytope([[-1.83, -1.0]], [-9.65])  # left of the second line is -1.83 x1 - x2 >= -9.65
    up1 = h1
    lo1 = Polytope([[-1.0, 2.0]], [1.0])
    right2 = h2
    left2 = Polytope([[1.83, 1.0]], [9.65])
    q = {
        (False, True): hull.intersection(up1).intersection(right2),  # mode 1
        (False, False): hull.intersection(up1).intersection(left2),  # mode 2
        (True, True): hull.intersection(lo1).intersection(right2),  # mode 3
        (True, False): hull.intersection(lo1).intersection(left2),  # mode 4
    }
    regions = [q[(False, True)], q[(False, False)], q[(True, True)], q[(True, False)]]
    A = [[[0.55, -0.5], [0.7, 0.65]], [[0.35, -0.5], [0.5, 0.15]],
         [[0.95, -0.5], [0.5, 0.65]], [[0.95, -0.5], [0.5, 0.65]]]  # fmt: skip
    c = [[3, -1], [2.5, 0], [0.5, -1.3], [3, 0]]
    S = PWASystem(regions, A, np.zeros((2, 1)), c, U=Box([0.0], [0.0]), domain=hull)
    x = np.array([[7.7, 2.5]])
    word = []
    for _ in range(6):
        word.append(int(S.region_of(x)[0]) + 1)
        x = S.step(x, [[0.0]])
    assert word == [3, 1, 1, 1, 2, 0]  # 0: mode Out
    x5 = S.step(np.array([[7.7, 2.5]]), [[0.0]])
    for _ in range(4):
        x5 = S.step(x5, [[0.0]])
    assert np.allclose(x5[0], [0.5489, 1.2808], atol=5e-5)


def _line(eps=0.01):
    """x+ = x + u on [0, 4], four unit regions, u in [-0.6, 0.6]."""
    edges = [np.arange(5.0)]
    return PWASystem.from_grid(edges, np.eye(1), np.eye(1), None, Box([-0.6], [0.6]))


def test_abstraction_sound_by_sampling():
    """Every concrete input within eps of an abstract input leads from its region into
    its successor set (and stays in the domain); stuttering inputs leave the region."""
    rng = np.random.default_rng(0)
    A = [np.array([[0.6, 0.2], [-0.1, 0.5]]), np.array([[0.7, 0.0], [0.1, 0.6]])]
    edges = [np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 2.0])]
    S = PWASystem.from_grid(
        edges, lambda t: A[(t[0] + t[1]) % 2], np.array([[0.3, 0.0], [0.0, 0.2]]),
        lambda t: (np.eye(2) - A[(t[0] + t[1]) % 2]) @ [1.0, 1.0],
        U=Box([-1.0, -1.0], [1.0, 1.0]),
    )  # fmt: skip
    eps = 0.05
    T = control_abstraction(S, eps)
    assert T.inputs and T.stats["large"] >= T.stats["kept"]
    for q in T.inputs:
        assert np.isfinite(q.radius) and all(P.is_bounded() for P in q.pieces)
        x = S.regions[q.region].sample(rng, 200)
        d = rng.standard_normal((200, 2))
        d *= eps * 0.99 * rng.random((200, 1)) / np.linalg.norm(d, axis=1, keepdims=True)
        y = S.step(x, q.center + d)
        r = S.region_of(y)
        assert np.all(r >= 0)
        assert set(r.tolist()) <= set(q.successors)
        if q.stuttering:  # constant input: the state leaves the region in finite time
            z = x.copy()
            for _ in range(2000):
                z = S.step(z, q.center[None, :])
                if np.all(S.region_of(z) != q.region):
                    break
            assert np.all(S.region_of(z) != q.region)


def test_stuttering_line(tmp_path):
    """On x+ = x + u, eventually staying in the last two regions (F G goal) needs the
    stuttering inputs from the first two: every input that moves the state may keep it in
    its region for a step, and only the stuttering mark rules out staying forever. In the
    goal, no input keeps the state still (an eps-ball around u = 0 is not allowed: it
    contains inputs of both signs), so the controller alternates between the two goal
    regions."""
    S = _line()
    T = control_abstraction(S, 0.01)
    assert T.stats["stuttering"] > 0
    aut = _hoa(
        'HOA: v1\nStates: 1\nStart: 0\nAP: 1 "goal"\nAcceptance: 1 Fin(0)\n--BODY--\n'
        "State: 0\n[0] 0\n[!0] 0 {0}\n--END--\n",
        tmp_path,
    )
    with_st = synthesize(T, aut, {"goal": [2, 3]})
    without = synthesize(T, aut, {"goal": [2, 3]}, stuttering=False)
    assert with_st.winning.tolist() == [True, True, True, True]
    assert without.winning.tolist() == [False, False, True, True]
    rng = np.random.default_rng(1)
    for x0 in (0.2, 1.5, 2.7):
        _, R, _ = with_st.simulate([x0], 60, rng)
        assert np.all(R[-10:] >= 2) and np.all(R >= 0)
    g = with_st.guarantee
    assert g.status == "new_unproven" and g.results == ("R-0048", "R-0049")
    assert without.guarantee.status == "published"
    assert without.guarantee.results == ("R-0048",)


def test_blocking_and_remark(tmp_path):
    """No stuttering, no reduction: more inputs, same regions."""
    S = _line()
    full = control_abstraction(S, 0.01, stuttering=False, reduce=False)
    red = control_abstraction(S, 0.01, stuttering=False)
    assert full.stats["kept"] >= red.stats["kept"]
    assert np.array_equal(full.states, red.states)


def test_disturbance_shrinks_inputs():
    """An additive disturbance gives fewer or equal input regions, still sound."""
    S0 = _line()
    S1 = PWASystem.from_grid([np.arange(5.0)], np.eye(1), np.eye(1), None, Box([-0.6], [0.6]),
                             W=Box([-0.05], [0.05]))  # fmt: skip
    T0, T1 = control_abstraction(S0, 0.01), control_abstraction(S1, 0.01)
    assert T1.stats["large"] <= T0.stats["large"] + T1.stats["subsets"]
    assert T1.guarantee.status == "new_unproven" and T0.guarantee.status == "published"
    rng = np.random.default_rng(2)
    for q in T1.inputs:
        x = S1.regions[q.region].sample(rng, 100)
        w = rng.uniform(-0.05, 0.05, (100, 1))
        r = S1.region_of(S1.step(x, q.center[None, :] + rng.uniform(-0.009, 0.009, (100, 1)), w))
        assert set(r.tolist()) <= set(q.successors)


def test_nonconvex_union_rejected():
    regions = [Polytope.from_box(Box([0, 0], [1, 1])), Polytope.from_box(Box([1, 0], [2, 1])),
               Polytope.from_box(Box([0, 1], [1, 2]))]  # fmt: skip
    with pytest.raises(ValueError, match="not convex"):
        PWASystem(regions, np.eye(2), np.eye(2), None, Box([0, 0], [0, 0]))


def test_hoa_files_load():
    for f in ("tank_always_refill.hoa", "toggle_persist_avoid.hoa", "toggle_oscillate.hoa"):
        assert read_hoa(DATA / f).is_deterministic()


def test_record_alternating_simulation_by_sampling():
    """The record: T_c on the left of an alternating simulation with region outputs and the
    eps-ball interface; every input in the ball sends a state of the region into a successor
    region of the abstract input (the play of Def. 4.19 with any answer from the ball)."""
    from ddma.core import DiscreteTimeSystem, Uncertainty, summarize_record

    S = PWASystem.from_grid([np.arange(5.0)], np.eye(1), np.eye(1), None, Box([-0.6], [0.6]),
                            W=Box([-0.05], [0.05]))  # fmt: skip
    T = control_abstraction(S, 0.01, stuttering=False)
    sysm = DiscreteTimeSystem(
        lambda x, u, w: S.step(x, u, w), Box([0.0], [4.0]), Box([-0.6], [0.6]),
        disturbance=Uncertainty(Box([-0.05], [0.05])),
    )  # fmt: skip
    rec = T.as_abstraction(sysm)
    assert summarize_record(rec).describe() == "abstraction record (alternating_simulation)"
    assert rec.guarantees[0].status == "new_unproven"  # additive disturbance (R-0048)
    F = rec.abstract.finite_transitions()
    rng = np.random.default_rng(3)
    itf = rec.relation.interface
    for reg, j in zip(*np.nonzero(F.enabled_mask)):
        ball = itf.concrete_inputs(None, reg, j)
        x = S.regions[reg].sample(rng, 50)
        u = ball.center + rng.uniform(-1, 1, (50, 1)) * ball.radius
        assert np.all(ball.contains(u))
        y = rec.concrete.step(x, u, rng.uniform(-0.05, 0.05, (50, 1)))
        out = rec.concrete.output_map(y)
        assert set(np.atleast_1d(out).tolist()) <= set(F.successors(reg, j).tolist())
        assert rec.relation.witness.contains(x[0], reg)


def test_record_concrete_starts_anywhere_in_the_domain():
    """T_c (on the left) starts in every region, so the record's concrete initial set is the
    whole domain even when the entry's X0 is smaller (Def. 4.19, condition 1; review m1)."""
    from ddma.core import DiscreteTimeSystem

    S = PWASystem.from_grid([np.arange(5.0)], np.eye(1), np.eye(1), None, Box([-0.6], [0.6]))
    T = control_abstraction(S, 0.01, stuttering=False)
    sysm = DiscreteTimeSystem(
        lambda x, u, w: S.step(x, u, w), Box([0.0], [4.0]), Box([-0.6], [0.6]),
        initial=Box([1.0], [1.5]),
    )  # fmt: skip
    rec = T.as_abstraction(sysm)
    assert rec.concrete.initial is rec.concrete.state_space
    assert rec.concrete.state_space == sysm.state_space


@pytest.mark.parametrize("shift", [-1e-14, 0.0, 1e-14])
def test_radius_equal_to_eps_does_not_count_as_larger(shift):
    """The largest input intervals of the line have the radius 0.5: with eps = 0.5 up to rounding
    none is left, on every processor; with a slightly smaller eps they count."""
    S = _line()
    top = max(q.radius for q in control_abstraction(S, 0.01, stuttering=False).inputs)
    assert control_abstraction(S, top * (1 + shift), stuttering=False).stats["large"] == 0
    assert control_abstraction(S, top * (1 - 1e-6), stuttering=False).stats["large"] > 0
