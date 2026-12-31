"""Predictive control with tubes from measurements (ddma.methods.tube_predictive)."""

import pickle
import sys
from pathlib import Path

import numpy as np
import pytest

from ddma.core import Box, CertificateNotProven, MatrixZonotope, NoSafePlan, Zonotope
from ddma.methods.tube_predictive import (
    TubeController,
    TubeDesign,
    TubeNotFound,
    _tube_rows,
    design_tube,
    error_tube,
    model_error,
)

pytest.importorskip("cvxpy")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproductions"))
import cdc2024_farjadnia as paper  # noqa: E402

X, U, W = Box([-2.0], [2.0]), Box([-1.0], [1.0]), ([-0.1], [0.1])
#: x+ = a x + u + w with a in [0.9, 1.1]
LINE = MatrixZonotope(np.array([[1.0, 1.0]]), np.array([[[0.1, 0.0]]]))


def line(**options):
    return design_tube(None, W, X, U, models=LINE, K=[[-1.0]], x_s=[0.0], u_s=[0.0], **options)


# ---------------------------------------------------------------- one state, numbers by hand


def test_the_example_by_hand():
    """Error 0.1 * 2 + 0.1 = 0.3; with u = u_n - (x - x_n) the old error is gone after one step, so
    the tube is [-0.3, 0.3] and the nominal plan keeps |x_n| <= 1.7, |u_n| <= 0.7."""
    d = line()
    assert np.allclose([d.system.errors.lo, d.system.errors.hi], [[-0.3], [0.3]], atol=1e-9)
    assert np.allclose(d.half_widths, 0.3, atol=1e-4) and np.allclose(d.corners.mean(axis=0), 0)
    limits = np.array(d.nominal_limits).ravel()
    assert np.allclose(limits, [-1.7, 1.7, -0.7, 0.7], atol=1e-4)
    # P = Q + K'RK = 2, Q = 1: the squared distance halves at least (here it is 0 at once)
    assert d.P[0, 0] == pytest.approx(2, abs=1e-5) and d.q == pytest.approx(0.5, abs=1e-5)
    # |K (x - x_s)| <= 0.7 on {2 x^2 <= alpha}: alpha = 0.98, and one percent is left free
    assert d.alpha == pytest.approx(0.98 * 0.99, abs=1e-3)


@pytest.mark.parametrize("sign", [1, -1])
def test_a_start_on_the_limit_with_the_worst_system(sign):
    """From x = 2 only u = -1 works: 1.1 * 2 - 1 + 0.1 = 1.3, the border of the next tube."""
    d, x = line(), np.array([2.0 * sign])
    c = TubeController(d)
    for k in range(8):
        s = c.step(x)
        if k == 0:
            assert s.source == "new" and s.input[0] == pytest.approx(-sign, abs=1e-4)
            first = c.settles(0.05).claim.steps
        assert abs(x[0] - s.nominal[0]) <= 0.3 + 1e-4 and U.contains(s.input)
        x = 1.1 * x + s.input + 0.1 * sign
        assert X.contains(x)
    assert s.source == "end" and s.cost is None and s.why == ""
    assert c.settles(0.05).claim.steps <= first
    assert "noise" in str(c.settles(0.05).all_assumptions())
    c.reset()
    assert c.step([0.0]).source == "end"  # at the set-point there is nothing to plan


@pytest.mark.parametrize("x", [2.0 + 1e-6, -2.1, 5.0])
def test_no_plan_outside_the_limits(x):
    with pytest.raises(NoSafePlan):
        TubeController(line()).step([x])


def test_refusals():
    with pytest.raises(TubeNotFound, match="no room"):  # 0.3 + 0.75 > 1
        design_tube(None, ([-0.85], [0.85]), X, U, models=LINE, K=[[-1.0]])
    with pytest.raises(TubeNotFound, match="does not stabilise"):
        design_tube(None, W, X, U, models=LINE, K=[[0.5]])
    with pytest.raises(TubeNotFound, match="P does not prove"):
        line(P=[[1.0]])
    with pytest.raises(TubeNotFound, match="positive definite"):
        line(Q=[[0.0]])
    with pytest.raises(ValueError, match="finite limits"):
        design_tube(None, W, Box([-np.inf], [2.0]), U, models=LINE)
    with pytest.raises(ValueError, match="symmetric"):
        design_tube(None, W, X, U, models=LINE, P=[[1.0, 0.0]])
    with pytest.raises(ValueError, match="K must"):
        design_tube(None, W, X, U, models=LINE, K=[[1.0, 0.0]])
    with pytest.raises(ValueError, match="R must be positive"):
        line(R=[[0.0]])
    with pytest.raises(TubeNotFound, match="may only be 0"):
        design_tube(None, W, Box([0], [0]), U, models=LINE)
    with pytest.raises(ValueError, match="share"):
        line(share=1.0)
    with pytest.raises(ValueError, match="at least one step"):
        line(steps=0)
    with pytest.raises(ValueError, match="take 2 states and inputs"):
        model_error(LINE, W, X, Box([-1, -1], [1, 1]))
    with pytest.raises(ValueError, match="nominal"):
        model_error(LINE, W, X, U, nominal=[[1.0]])
    with pytest.raises(TypeError, match="matrix zonotope"):
        model_error(np.eye(1, 2), W, X, U)
    with pytest.raises(ValueError, match="two states"):
        line().starts()
    c = TubeController(line())
    with pytest.raises(ValueError, match="first step"):
        c.settles(0.1)
    c.step([1.0])
    with pytest.raises(ValueError, match="positive"):
        c.settles(0.0)


# ---------------------------------------------------------------- the error set and the tube


def test_the_error_set_holds_every_error_and_is_reached():
    rng = np.random.default_rng(1)
    center, gens = rng.normal(size=(2, 3)), 0.1 * rng.normal(size=(4, 2, 3))
    models = MatrixZonotope(center, gens)
    box, inputs = Box([-1, 0.5], [2, 3]), Box([-0.5], [1])
    nominal = center + 0.05
    e = model_error(models, ([-0.2, 0], [0.1, 0.3]), box, inputs, nominal).errors
    z = np.c_[box.sample(rng, 4000), inputs.sample(rng, 4000)]
    corners = np.array(np.meshgrid([-1, 2], [0.5, 3], [-0.5, 1])).reshape(3, -1).T
    z = np.vstack([z, np.repeat(corners, 16, axis=0)])
    signs = np.array(np.meshgrid(*[[-1, 1]] * 4)).reshape(4, -1).T
    b = np.vstack([rng.uniform(-1, 1, (4000, 4)), np.tile(signs, (8, 1))])
    at = np.einsum("ij,rj->ri", center - nominal, z) + np.einsum("rk,kij,rj->ri", b, gens, z)
    lo, hi = at.min(axis=0) + [-0.2, 0], at.max(axis=0) + [0.1, 0.3]
    assert np.all(lo >= e.lo) and np.all(hi <= e.hi)
    assert np.allclose(lo, e.lo, atol=1e-9) and np.allclose(hi, e.hi, atol=1e-9)


def test_the_tube_takes_its_own_errors():
    A, e = np.array([[0.6, 0.5], [-0.3, 0.7]]), Box([0.1, -0.2], [0.4, 0.1])  # 0 is not in it
    t = np.linspace(0, 2 * np.pi, 60)
    D = np.c_[np.cos(t), np.sin(t)]
    push = np.maximum(D * e.lo, D * e.hi).sum(axis=1)
    sizes = []
    for share in (0.5, 0.1, 0.01):
        S = error_tube(A, e, share)
        assert np.all(S.support(D @ A) + push < S.support(D))
        sizes.append(S.radius()[0])
        T, corners = _tube_rows(A, e, S, np.eye(2), np.zeros((1, 2)))
        assert np.allclose(np.max(corners @ D.T, axis=0), S.support(D))
        assert np.allclose(np.max(corners @ T.H.T, axis=0), T.k)
    assert sizes[0] > sizes[1] > sizes[2]
    with pytest.raises(TubeNotFound, match="stabilise"):
        error_tube(np.eye(2), e)
    with pytest.raises(TubeNotFound, match="too slowly"):
        error_tube(0.9999 * np.eye(2), e)


def test_lemma_2_of_the_paper_can_be_too_small():
    """R-0397, item 3: x+ = 0.9 x + 0.5 u + w, |w| <= 0.9, two measurements, |x| <= 5, |u| <= 1."""
    true, noise = np.array([0.9, 0.5]), 0.9
    data, after = np.eye(2), np.zeros(2)  # (x, u) = (1, 0) and (0, 1), both go to 0
    assert np.all(np.abs(after - data @ true) <= noise)
    size = noise * np.sqrt(2)  # the models that explain it: both entries within 0.9
    z = np.array([-5.0, -1.0])
    delta = min(np.linalg.norm(z - d) for d in data)
    assert delta == pytest.approx(np.sqrt(29))
    low = (after - data @ np.zeros(2)).min() - noise  # nominal model 0
    assert low - size * delta / 2 == pytest.approx(-4.327, abs=1e-3)
    assert true @ z == pytest.approx(-5.0)
    assert true @ z > low - size * delta  # enough with delta for this nominal model
    corner = np.array([-noise, -noise])
    low = (after - data @ corner).min() - noise
    assert (true - corner) @ z < low - size * delta - 3  # not for another one of the set
    gens = noise * np.eye(2)[:, None, :]
    e = model_error(MatrixZonotope(np.zeros((1, 2)), gens), ([-0.9], [0.9]), Box([-5], [5]), U)
    assert np.allclose([e.errors.lo, e.errors.hi], [[-6.3], [6.3]])


# ---------------------------------------------------------------- found by the review


INTEGRATOR = np.array([[1.0, 1.0, 0.5], [0.0, 1.0, 1.0]])


def known(M):
    return MatrixZonotope(np.asarray(M, float), np.zeros((0, *np.shape(M))))


@pytest.mark.parametrize("noise", [0.0, 1e-6])
def test_no_or_little_noise(noise):
    w = noise * np.ones(2)
    d = design_tube(None, (-w, w), paper.X1, paper.U1, models=known(INTEGRATOR), steps=7)
    c, x = TubeController(d), np.array([-5.0, -1.0])
    for _ in range(12):
        x = INTEGRATOR @ np.r_[x, c.act(x)] + w
        assert paper.X1.contains(x)
    assert np.max(np.abs(x - d.x_s)) < 0.1


def test_a_state_without_noise():
    M = [[1, 0.1, 0.005], [0, 1, 0.1]]
    limits = Box([-5, -3], [5, 3]), Box([-3], [3])
    d = design_tube(None, ([0, -0.01], [0, 0.01]), *limits, models=known(M), R=[[0.01]])
    assert 0.005 < d.half_widths[0] < 0.05
    # three integrators, in both orders
    h = 0.5
    M = np.array([[1, h, h**2 / 2, h**3 / 6], [0, 1, h, h**2 / 2], [0, 0, 1, h]])
    limits = Box([-5] * 3, [5] * 3), Box([-5], [5])
    w, sizes = np.array([0, 0, 0.01]), []
    for order in ([0, 1, 2], [2, 1, 0]):
        N = M[np.ix_(order, [*order, 3])]
        d = design_tube(None, (-w[order], w[order]), *limits, models=known(N))
        sizes.append(d.half_widths[order])
    assert np.allclose(*sizes, rtol=0.6) and np.max(sizes) < 0.1


@pytest.mark.parametrize("unit", [1e-6, 1e6])
def test_the_units_do_not_matter(unit):
    M = INTEGRATOR * [1, 1, unit]  # the state in other units
    w, box = 0.02 * unit * np.ones(2), Box(paper.X1.lo * unit, paper.X1.hi * unit)
    Q = np.eye(2) / unit**2
    d = design_tube(None, (-w, w), box, paper.U1, models=known(M), Q=Q, x_s=[0, 0], steps=7)
    c, x = TubeController(d), np.array([-5.0, -1.0]) * unit
    for _ in range(12):
        x = M @ np.r_[x, c.act(x)] + w
        assert box.contains(x)
    assert np.max(np.abs(x)) < 0.3 * unit
    assert d.starts(4).contains(d.x_s)


def test_settling_is_not_forgotten():
    d = line()
    c, x, bounds = TubeController(d), np.array([2.0]), []
    for _ in range(12):
        x = 0.9 * x + c.act(x) - 0.1
        bounds.append(c.settles(0.05).claim.steps)
    assert bounds == sorted(bounds, reverse=True) and bounds[-1] <= 3


def test_settling_with_three_states_names_the_set_that_is_used():
    M = np.array([[1, 0.5, 0, 0, 0.1], [0, 0.9, 0.2, 1, 0], [0.1, 0, 0.8, 0, 1]])
    w = 0.05 * np.ones(3)
    limits = Box([-4] * 3, [4] * 3), Box([-3, -3], [3, 3])
    d = design_tube(None, (-w, w), *limits, models=known(M), x_s=[0] * 3, steps=8)
    x = np.array([-0.3172826, 0.13231546, 0.08663393]) * 0.98
    c = TubeController(d)
    for _ in range(40):  # the noise pushes towards one row of the tube
        x = M @ np.r_[x, c.act(x)] + w * np.sign(d.tube.H[0])
        if c.settles(1e-3).claim.steps <= c._time:
            assert np.all(d.tube.H @ (x - d.x_s) <= d.tube.k + 2e-3)
    assert c.settles(1e-3).claim.steps < 40


def test_a_state_outside_the_tube_is_reported():
    d = line()
    c = TubeController(d)
    c.step([0.0])
    s = c.step([0.9])  # 0.3 is the most that the noise allows
    assert s.unexpected and abs(s.nominal[0] - 0.9) <= 0.3 + 1e-4
    with pytest.raises(CertificateNotProven, match="left the tube"):
        c.settles(0.05)
    assert not c.step(1.0 * np.array([0.9]) + s.input).unexpected
    with pytest.raises(NoSafePlan):
        c.step([3.0])
    c.reset()
    c.step([0.0])
    assert c.settles(0.05).claim.steps >= 0


def test_one_wrong_reading_and_a_failing_solver(monkeypatch):
    """The old plan is not used again after a state outside the tube, and nothing is mislabelled."""
    c = TubeController(line())
    c.step([1.9])
    with pytest.raises(NoSafePlan):
        c.step([5.0])
    with monkeypatch.context() as m:
        m.setattr(TubeDesign, "plan", lambda self, x: None)
        with pytest.raises(NoSafePlan):
            c.step([1.9])
        assert c.step([0.9]).source == "end"  # in the end set
    c.reset()
    c.step([0.0])
    s = c.step([0.9])
    assert s.source != "old" and not c.step([0.9 + s.input[0]]).unexpected


def test_the_end_rule_after_a_wrong_state():
    """Outside the tube and no plan found, but in the end set: its rule is proven there."""
    M = np.array([[1, 0.1, 0.005], [0, 1, 0.1]])
    w, limits = np.array([0.001, 0.002]), (Box([-5, -3], [5, 3]), Box([-3], [3]))
    d = design_tube(None, (-w, w), *limits, models=known(M), R=[[0.1]], x_s=[0, 0], steps=3)
    c, x = TubeController(d), np.array([3.2225, -1.8056])
    c.step([0.0, 0.0])
    assert d.plan(x) is None
    for t in range(40):
        s = c.step(x)
        assert s.source == "end" and s.unexpected == (t == 0) and abs(s.input[0]) <= 3
        x = M @ np.r_[x, s.input] + w * (-1) ** t
    assert np.linalg.norm(x) < 0.3
    with pytest.raises(CertificateNotProven, match="left the tube"):
        c.settles(0.05)


def test_the_end_rule_when_the_planner_breaks(monkeypatch):
    def broken(self, x):
        raise RuntimeError("no licence")

    c = TubeController(line())
    c.step([0.0])
    monkeypatch.setattr(TubeDesign, "plan", broken)
    assert c.step([0.9]).source == "end"
    with pytest.raises(NoSafePlan):
        c.step([1.9])


def test_no_input_beyond_the_limits_after_a_wrong_state():
    """States of size 1 and inputs of size 1e9: the tolerance of the inputs is none of the state."""
    M = known([[1.5, 1e-9]])
    d = design_tube(
        None, ([-0.1], [0.1]), Box([-3], [3]), Box([-1e9], [1e9]), models=M, K=[[-1.5e9]]
    )
    c = TubeController(d)
    c.step([1.0])
    try:
        assert abs(c.step([2.6]).input[0]) <= 1e9
    except NoSafePlan:
        pass


def test_a_noise_much_smaller_in_one_state():
    M = known([[1.32, -0.14, 1.76], [0.34, 0.60, 0.2]])
    w, box = np.array([0.0156, 0.000165]), Box([-1, -2], [1, 2])
    d = design_tube(None, (-w, w), box, U, models=M, R=[[0.1]], steps=5)
    rng = np.random.default_rng(0)
    for x in 0.4 * box.sample(rng, 6):
        TubeController(d).step(x)  # a plan is found and proven


def test_an_input_at_a_thin_face():
    M = known([[0.78, -0.6, -0.11], [-0.15, 0.89, -1.26]])
    w, box = 1e-4 * np.ones(2), Box([-1, -1], [1, 1])
    S = design_tube(None, (-w, w), box, U, models=M, R=[[1.0]], steps=7).starts()
    rng = np.random.default_rng(0)
    a, b = S.vertices, np.roll(S.vertices, 1, axis=0)
    x = np.vstack([t * a + (1 - t) * b for t in rng.uniform(0, 1, 30)])
    x = np.vstack([x, 0.999 * x, [[0.4450070660098336, -0.9997579359638518]]])
    x = x[S.contains(x)]
    y = np.c_[x, S.answer(x)] @ M.center.T
    e = S.design.system.errors
    push = np.maximum(S.hull.H * e.lo, S.hull.H * e.hi).sum(axis=1)
    assert len(x) > 100 and np.all(y @ S.hull.H.T + push <= S.hull.k + 1e-12)


def test_an_input_almost_at_a_corner():
    """A linear program takes a state 1e-7 from a corner for the corner itself."""
    M = known([[1.38, 0.38, -0.42, -1.07], [0.01, 1.17, 0.28, -1.67], [-0.23, 0.25, 0.54, -0.77]])
    w, box = 1e-4 * np.ones(3), Box([-1] * 3, [1] * 3)
    S = design_tube(None, (-w, w), box, U, models=M, R=[[1.0]], steps=5).starts()
    x = [[0.2456763418502017, 0.9999988000696929, 0.9999806606521081]]
    for part in (3e-8, 1e-7, 3e-7):
        x = np.vstack([x, S.vertices + part * (np.roll(S.vertices, 7, axis=0) - S.vertices)])
    x = x[S.contains(x)]
    after = np.c_[x, S.answer(x)] @ M.center.T
    push = np.maximum(S.hull.H * -w, S.hull.H * w).sum(axis=1)
    assert len(x) > 50 and np.all(after @ S.hull.H.T + push <= S.hull.k + 1e-11)


def test_the_end_rule_is_refused_when_due(monkeypatch):
    from ddma.core.controller import plans

    d = line(steps=4)
    c, x, check = TubeController(d), np.array([1.9]), plans.check_plan
    x = x + c.step(x).input

    def refuse(*a, **k):
        raise CertificateNotProven("refused")

    monkeypatch.setattr(plans, "check_plan", refuse)
    sources = []
    for _ in range(8):
        s = c.step(x)
        sources.append(s.source)
        x = x + s.input + 0.1
        assert X.contains(x)
    assert sources[-1] == "end" and "old" in sources
    monkeypatch.setattr(plans, "check_plan", check)


def test_a_failed_solve_and_a_copy(design, monkeypatch):
    import cvxpy as cp

    solve, calls = cp.Problem.solve, []

    def sometimes(self, *a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise cp.error.SolverError("numerical error")
        return solve(self, *a, **k)

    monkeypatch.setattr(cp.Problem, "solve", sometimes)
    S = design.starts(4)
    T = pickle.loads(pickle.dumps(S))
    assert np.array_equal(T.answer(T.vertices.mean(axis=0)), S.answer(S.vertices.mean(axis=0)))


def test_an_input_for_every_state_at_a_face():
    M = np.array([[0.9, 0, 0, 1], [0, 0.8, 0, 1], [0, 0, 0.7, 1]])
    w = 0.02 * np.ones(3)
    limits = Box([-1] * 3, [1] * 3), U
    S = design_tube(None, (-w, w), *limits, models=known(M)).starts()
    rng = np.random.default_rng(0)
    from scipy.spatial import ConvexHull

    faces = S.vertices[ConvexHull(S.vertices).simplices]
    pick = faces[rng.integers(len(faces), size=2000)]
    x = np.einsum("ri,rij->rj", rng.dirichlet(np.ones(3), 2000), pick)
    x = x + 1e-9 * (S.vertices.mean(axis=0) - x)
    x = x[S.contains(x)]
    assert len(x) > 500
    after = np.c_[x, S.answer(x)] @ M.T
    e = S.design.system.errors
    push = np.maximum(S.hull.H * e.lo, S.hull.H * e.hi).sum(axis=1)
    assert np.all(after @ S.hull.H.T + push <= S.hull.k + 1e-9)


# ---------------------------------------------------------------- the paper


@pytest.fixture(scope="module")
def results():
    return paper.main([])


def test_the_runs_of_the_paper(results):
    assert max(results["ex1"]["x"], results["ex1"]["u"]) < 1e-6
    assert min(results["ex1 squared"]["x"], results["ex1 squared"]["u"]) > 0.1
    assert results["ex2"]["x"] < 1e-4 and results["ex2"]["u"] < 1e-3
    assert results["ex1"]["noise"] < 1
    assert results["limits1"] < 1e-9
    assert results["limits2"] < 1e-3 and results["table2"]["alpha"] == 0
    assert results["table1"]["alpha"] == pytest.approx(0.0677642854, abs=1e-9)


def test_what_does_not_hold_in_the_paper(results):
    assert results["leave 2"]["limits kept"] and results["leave 2"]["outside"] > 0.12
    assert results["leave 7"]["limits kept"] and results["leave 7"]["state"][0] > 0.9  # limit 0.5
    assert results["decrease 1"] == pytest.approx(0.857, abs=1e-3)
    assert results["decrease 1 without Q"] < 0
    assert results["decrease 2"] > 0.16 and results["radius 2"] > 1.03


def test_the_proven_version_on_the_paper_example(results):
    assert results["inside"] and results["switch"] <= 10 and results["settles"] <= 20
    assert np.allclose(results["tube"], [0.124, 0.118], atol=2e-3)
    assert "no room" in results["paper's models"]


# ---------------------------------------------------------------- two and three states


@pytest.fixture(scope="module")
def design():
    d = dict(np.load(paper.DATA))
    return design_tube(
        d["X_0"].T, Zonotope(np.zeros(2), paper.G1), paper.X1, paper.U1, R=[[0.01]], x_s=[0, 0],
        inputs=d["U_0"].T, successors=d["X_1"].T,
    )  # fmt: skip


def run(design, x, steps, seed=0, extreme=True):
    c, rng = TubeController(design), np.random.default_rng(seed)
    for _ in range(steps):
        s = c.step(x)
        tube = design.set_at(s.nominal)
        assert np.all(tube.H @ x <= tube.k + 1e-9) and paper.X1.contains(x)
        assert paper.U1.contains(s.input)
        b = rng.uniform(-1, 1, 2)
        x = paper.A1 @ x + paper.B1 @ s.input + paper.G1 @ (np.sign(b) if extreme else b)
        yield c, s


def test_the_run_goes_on_whatever_the_solver_does(design, monkeypatch):
    """After the first plan the solver fails, or gives dear or useless plans: the old plan leads to
    the end set, and the bound on the steps still holds."""
    plan, calls = TubeDesign.plan, []

    def broken(self, x):
        calls.append(1)
        if len(calls) == 1:
            return plan(self, x)
        states, inputs = plan(self, x)
        if len(calls) % 3 == 0:
            return None
        if len(calls) % 3 == 1:  # costs more
            inputs = inputs + 0.2 * (-1.0) ** np.arange(len(inputs))[:, None]
            return self.follow(states[0], inputs), inputs
        return self.follow(states[0], 0 * inputs), 0 * inputs  # ends elsewhere

    monkeypatch.setattr(TubeDesign, "plan", broken)
    steps = list(run(design, np.array([-5.0, -2.0]), design.steps + 8))
    sources = [s.source for _, s in steps]
    assert sources[0] == "new" and set(sources[1:-1]) == {"old", "end"}
    assert sources[design.steps] == "end"
    control = steps[-1][0]
    claim = control.settles(0.1).claim
    assert claim.steps <= design.steps + 15


def test_the_nominal_state_is_near_after_the_proven_number_of_steps(design):
    radius, bound = 0.05, np.inf
    for k, (c, s) in enumerate(run(design, np.array([0.3, -0.5]), 25, seed=3)):
        bound = min(bound, c.settles(radius).claim.steps)
        if k >= bound:
            assert design.distance(s.nominal) <= radius**2 * (1 + 1e-9)
    assert bound < 25


def test_safe_starts(design):
    S = design.starts(directions=8)
    A, B, e = design.system.A, design.system.B, design.system.errors
    H, k = S.hull.H, S.hull.k
    rng = np.random.default_rng(5)
    x = S.vertices[rng.integers(len(S.vertices), size=2000)]  # the edges and the inside
    y = S.vertices[rng.integers(len(S.vertices), size=2000)]
    x = 0.5 * x + 0.5 * y
    x = x[S.contains(x)]
    assert len(x) > 1000
    u = S.answer(x)
    assert np.all((u >= paper.U1.lo) & (u <= paper.U1.hi))
    push = np.maximum(H * e.lo, H * e.hi).sum(axis=1)
    assert np.all((x @ A.T + u @ B.T) @ H.T + push <= k + 1e-12)
    assert np.allclose(S.answer(x[0]), u[0]) and S.contains(x[0]) is True
    assert not S.contains([0.5 + 1e-6, 0.0]) and S.hull.volume() > 25
    with pytest.raises(ValueError, match="not in the set"):
        S.answer([3.0, 0.0])
    assert S.guarantee.results == ("R-0398",)


def test_three_states_two_inputs_and_another_set_point():
    A = np.array([[1.0, 0.5, 0], [0, 0.9, 0.2], [0.1, 0, 0.8]])
    B = np.array([[0, 0.1], [1.0, 0], [0, 1.0]])
    rng = np.random.default_rng(2)
    gens = 0.004 * rng.normal(size=(3, 3, 5))
    models = MatrixZonotope(np.hstack([A, B]), gens)
    X3, U3 = Box([-1, -2, 0], [3, 2, 3]), Box([-1, -1], [1, 1])
    w = 0.01 * np.ones(3)
    d = design_tube(None, (-w, w), X3, U3, models=models, x_s=[1.0, 0.0, 1.0], steps=6)
    assert np.allclose(d.system.A @ d.x_s + d.system.B @ d.u_s, d.x_s, atol=1e-9)
    assert np.linalg.norm(d.x_s - [1, 0, 1]) < 0.4 and np.max(np.abs(d.u_s)) > 0.01
    H, T, e = d.tube.H, d.corners, d.system.errors  # a polytope that takes its own errors
    A_K = d.system.A + d.system.B @ d.K
    push = np.maximum(H * e.lo, H * e.hi).sum(axis=1)
    assert np.all(np.max(T @ (H @ A_K).T, axis=0) + push < d.tube.k)
    true = models.center + np.tensordot([1, -1, 1], gens, 1)
    c, x = TubeController(d), np.array([1.6, 0.4, 1.3])
    for _ in range(12):
        u = c.act(x)
        assert X3.contains(x) and U3.contains(u)
        x = true @ np.r_[x, u] + w * np.sign(rng.normal(size=3))
    assert np.all(d.set_at(d.x_s).H @ x <= d.set_at(d.x_s).k + 0.05)
    free = design_tube(None, (-w, w), X3, U3, models=models, steps=6)  # the point with most room
    assert np.allclose(free.system.A @ free.x_s + free.system.B @ free.u_s, free.x_s, atol=1e-9)
    S = free.starts(directions=4)
    assert S.contains(free.x_s) and U3.contains(S.answer(free.x_s))
