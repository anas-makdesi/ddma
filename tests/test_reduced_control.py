"""Control through a reduced model (ddma.methods.reduced_control, R-0036), finite-horizon safety
(ddma.safety_horizon) and the output-safety control task of the comparison harness."""

import numpy as np
import pytest

pytest.importorskip("scipy")

from ddma import benchmarks, safety_horizon  # noqa: E402
from ddma.core import Box, DiscreteTime, LinearSystem  # noqa: E402
from ddma.methods.reduced_control import (  # noqa: E402
    balanced_reduction,
    control_through_reduction,
    error_range,
    full_state_horizon,
    state_range,
)


@pytest.fixture(scope="module")
def bas():
    return benchmarks.get("bas7_control")


def _vertex_runs(model, X0, U, W, steps, n, rng):
    """Errors y_k - y_hat_k of n joint runs with random vertex inputs, disturbances and x0."""
    plant = model.plant
    out = np.zeros((n, steps + 1, plant.C.shape[0]))
    for i in range(n):
        x = np.where(rng.random(X0.lo.size) < 0.5, X0.lo, X0.hi)
        xr = model.pair(x)
        for k in range(steps + 1):
            out[i, k] = plant.C @ x - model.output(xr)
            u = np.where(rng.random(U.lo.size) < 0.5, U.lo, U.hi)
            w = np.where(rng.random(W.lo.size) < 0.5, W.lo, W.hi)
            x = plant.A @ x + plant.B @ u + plant.E @ w + plant.c
            xr = model.step(xr, u)
    return out


def test_error_range_contains_runs_and_is_tight(bas):
    s, X0, U, W = bas.system, bas.sets["X0"], bas.sets["U"], bas.sets["W"]
    model = balanced_reduction(s, 2, [18.5], 0.5 * (W.lo + W.hi))
    lo, hi = error_range(model, X0, U, W, steps=6)
    runs = _vertex_runs(model, X0, U, W, 6, 300, np.random.default_rng(0))
    assert np.all(runs >= lo - 1e-12) and np.all(runs <= hi + 1e-12)
    # attained: the extreme vertex choice reaches the bound (R-0036, Proposition 4)
    assert np.all(lo <= hi)
    assert np.max(np.abs(runs.min(axis=0) - lo)) < 0.5 * np.max(hi - lo)


def test_error_range_matches_reduction_without_disturbance():
    from ddma.methods.reduction import balanced_truncation
    from ddma.methods.reduction import error_range as bt_range

    rng = np.random.default_rng(1)
    n = 6
    A = np.diag(rng.uniform(0.2, 0.9, n)) + 0.05 * rng.standard_normal((n, n))
    B, C = rng.standard_normal((n, 1)), rng.standard_normal((1, n))
    sys_ = LinearSystem(
        A=A, B=B, C=C, state_space=Box(np.full(n, -np.inf), np.full(n, np.inf)),
        input_space=Box([-1.0], [1.0]), time=DiscreteTime(1.0),
    )  # fmt: skip
    X0, U = Box(np.full(n, -0.1), np.full(n, 0.2)), Box([-1.0], [1.0])
    model = balanced_reduction(sys_, 2, [0.0])
    lo, hi = error_range(model, X0, U, steps=10)
    blo, bhi = bt_range(balanced_truncation(sys_, 2), X0, U, steps=10)
    assert np.allclose(lo, blo, atol=1e-8) and np.allclose(hi, bhi, atol=1e-8)


def test_state_range_is_exact_for_identity_output():
    A = np.array([[0.5, 0.1], [0.0, 0.8]])
    B = np.array([[1.0], [0.5]])
    lo, hi = state_range(A, B, None, Box([0, 0], [1, 1]), Box([-1], [1]), steps=3)
    # brute force over vertices
    import itertools

    vals = []
    for x0 in itertools.product((0, 1), repeat=2):
        for us in itertools.product((-1, 1), repeat=3):
            x = np.array(x0, float)
            traj = [x]
            for u in us:
                x = A @ x + B[:, 0] * u
                traj.append(x)
            vals.append(traj)
    vals = np.array(vals)
    assert np.allclose(vals.min(axis=0), lo) and np.allclose(vals.max(axis=0), hi)


def test_safety_horizon_backward_recursion():
    """1-D integrator x+ = x + u on [0, 10) with 10 cells, u in {-1, 0, 1}; safe set
    shrinking in time: [0, 10) at k = 0, then [2, 8) and [4, 6) at k = 2."""
    from ddma.methods.symbolic import build_box_abstraction

    def image(lo, hi, u):
        return lo + u, hi + u

    abst = build_box_abstraction(image, Box([0.0], [10.0]), np.array([[-1.0], [0.0], [1.0]]), (10,))
    centres = np.arange(10) + 0.5
    safe = np.array(
        [np.ones(10, bool), (centres > 2) & (centres < 8), (centres > 4) & (centres < 6)]
    )
    hc = safety_horizon(abst, safe)
    # cells meeting the box image include touching neighbours (closed cells), so a cell
    # survives one step only if all neighbours within one cell are good
    assert hc.domains[2].tolist() == safe[2].tolist()
    assert hc.horizon == 2
    for q in np.flatnonzero(hc.domains[0]):
        for p in hc.allowed_inputs(q, 0):
            nxt = abst.successor_cells(q, p)
            assert np.all(hc.domains[1][nxt])
    assert hc.allowed_inputs(0, 5).size == 0


def test_reduced_controller_is_sound_on_the_plant(bas):
    from ddma.comparison._reduced_control import closed_loop

    s, X0, U, W = bas.system, bas.sets["X0"], bas.sets["U"], bas.sets["W"]
    safe = bas.spec.sets["safe_output"]
    res = control_through_reduction(
        s, X0, U, W, safe, 6, order=2, cells=(40, 40), inputs=np.linspace(15, 22, 8)[:, None]
    )
    assert res.guarantee.status == "new_unproven"  # cites R-0036 (new, reviewed)
    rng = np.random.default_rng(3)
    pts = rng.uniform(X0.lo, X0.hi, (300, 7))
    cert = res.certified(pts)
    assert 0.2 < cert.mean() < 1.0
    ctrl = res.controller
    assert not ctrl.measures_plant
    for x0 in pts[cert][:40]:
        ys = closed_loop(s, ctrl, x0, W, 6, rng)
        assert ys is not None and np.all(ys >= safe.lo) and np.all(ys <= safe.hi)
    assert ctrl.start(pts[~cert][0]) is None


def test_full_state_route_runs(bas):
    s, X0, U, W = bas.system, bas.sets["X0"], bas.sets["U"], bas.sets["W"]
    res = full_state_horizon(
        s, X0, U, W, bas.spec.sets["safe_output"], 6, cells=(3, 3, 2, 2, 2, 2, 2),
        inputs=np.linspace(15, 22, 8)[:, None],
    )  # fmt: skip
    assert res.controller.measures_plant
    assert res.abstraction.n_states == 3 * 3 * 2**5
    # far too coarse for a 1 degree band: certifies nothing
    assert not res.certified(X0.lo + 0.5 * (X0.hi - X0.lo)).any()


def test_harness_quick(bas):
    from ddma import comparison as cmp

    names = [m.name for m in cmp.methods("output_safety_control")]
    assert names == [
        "ddma.data_balanced_truncation.plan.k2",
        "ddma.data_balanced_truncation.plan.k3",
        "ddma.data_balanced_truncation.plan.k4",
        "ddma.data_reduced_models.free_run",
        "ddma.dc_gain_reduction.truncate.k2",
        "ddma.dc_gain_reduction.truncate.k2.least_error",
        "ddma.dc_gain_reduction.truncate.k3",
        "ddma.dc_gain_reduction.truncate.k3.least_error",
        "ddma.hierarchical_control.invariant.k2.measured",
        "ddma.hierarchical_control.invariant.k3.measured",
        "ddma.jacobian_image.full_state.horizon",
        "ddma.knowledge.horizon",
        "ddma.late_readings.knowledge.horizon",
        "ddma.measured.reading_cells.horizon",
        "ddma.reduced_control.bt.k1.measured",
        "ddma.reduced_control.bt.k2",
        "ddma.reduced_control.bt.k2.measured",
        "ddma.reduced_control.bt.k3",
        "ddma.reduced_control.bt.k3.measured",
        "ddma.reduced_control.measured_plan",
        "ddma.reduced_control.open_loop_exact",
    ]
    # the two grids for readings with an error run on the entries with sets["V"]
    # (tests/test_measured_control_compare.py)
    skip = ("ddma.knowledge", "ddma.measured", "ddma.late_readings")
    names = [n for n in names if not n.startswith(skip)]
    r = cmp.compare(benchmarks=["bas7_control"], methods=names, raise_errors=True)
    by = {x.method: x for x in r.runs}
    assert all(x.status == "ok" for x in r.runs)
    for x in r.runs:
        assert x.metrics["violation_rate"] == 0.0 and x.metrics["undefined_rate"] == 0.0
    assert by["ddma.reduced_control.open_loop_exact"].metrics["certified_fraction"] == 1.0
    assert by["ddma.reduced_control.bt.k2"].metrics["certified_fraction"] > 0.3
    assert by["ddma.jacobian_image.full_state.horizon"].metrics["certified_fraction"] == 0.0


def test_api_checks(bas):
    s, X0, U, W = bas.system, bas.sets["X0"], bas.sets["U"], bas.sets["W"]
    safe = bas.spec.sets["safe_output"]
    pts = np.linspace(15, 22, 8)[:, None]
    res = control_through_reduction(
        s, (X0.lo, X0.hi), (U.lo, U.hi), (W.lo, W.hi), safe, 6, order=2, cells=(20, 20),
        inputs=pts,
    )  # fmt: skip
    with pytest.raises(ValueError, match="give the box W"):
        control_through_reduction(s, X0, U, None, safe, 6, order=2, cells=(20, 20), inputs=pts)
    ctrl = res.controller
    x0 = X0.lo + 0.5 * (X0.hi - X0.lo)
    mem = ctrl.start(x0)
    if mem is not None:
        with pytest.raises(ValueError, match="pick"):
            ctrl.choose(x0, mem, pick="rand")
        u, p = ctrl.choose(x0, mem)
        nxt = ctrl.update(mem, p)
        assert np.allclose(nxt[0], res.model.step(mem[0], u)) and nxt[1] == 1
        with pytest.raises(IndexError):
            ctrl.update(mem, 8)


def _assert_same_tree(new, saved, path="ref"):
    if isinstance(new, dict):
        assert isinstance(saved, dict) and new.keys() == saved.keys(), path
        for k in new:
            _assert_same_tree(new[k], saved[k], f"{path}.{k}")
    elif isinstance(new, (bool, str)) or new is None:
        assert new == saved, path
    elif isinstance(new, list) and any(isinstance(v, (dict, type(None))) for v in new):
        assert isinstance(saved, list) and len(new) == len(saved), path
        for i, (a, b) in enumerate(zip(new, saved)):
            _assert_same_tree(a, b, f"{path}[{i}]")
    else:
        np.testing.assert_allclose(
            np.asarray(new, float), np.asarray(saved, float), rtol=1e-10, atol=1e-13, err_msg=path
        )


def _swap(d, lo, hi, s):
    """The box ``d[lo], d[hi]`` with the coordinates mirrored where ``s`` is -1."""
    a, b = np.array(d[lo]), np.array(d[hi])
    d[lo], d[hi] = np.where(s > 0, a, -b).tolist(), np.where(s > 0, b, -a).tolist()


def _mirror(a, axis, cells, mirrored):
    """``a`` with its cells (``axis``, column-major) reversed in the ``mirrored`` coordinates."""
    a = np.moveaxis(np.array(a), axis, 0)
    box = np.flip(a.reshape(*cells, *a.shape[1:], order="F"), axis=tuple(mirrored))
    return np.moveaxis(box.reshape(a.shape, order="F"), 0, axis)


def _with_signs_of(new, saved):
    """The reference ``new`` in the reduced coordinates of ``saved``. The sign of each reduced
    state is arbitrary: the singular vectors of the balanced truncation are unique only up to it,
    and LAPACK builds pick different ones (macOS and Linux ARM against Linux x86-64)."""
    for order in (2, 3):
        k = new[f"k{order}"]
        s = np.sign(np.sum(np.multiply(k["M"], saved[f"k{order}"]["M"]), axis=1))
        assert np.all(s != 0)
        k["Ar"] = (s[:, None] * np.array(k["Ar"]) * s).tolist()
        k["Cr"] = (np.array(k["Cr"]) * s).tolist()
        for name in ("Br", "M"):
            k[name] = (s[:, None] * np.array(k[name])).tolist()
        for name in ("cr", "m"):
            k[name] = (s * np.array(k[name])).tolist()
        _swap(k, "rlo", "rhi", s)
        _swap(new[f"ctr_k{order}"], "grid_lo", "grid_hi", s)
        if order == 3:
            continue
        # the grid is symmetric around 0: mirroring a state reverses the cells of its axis
        grid = new["grid"]
        cells, mirrored = np.array(grid["cells"]), np.flatnonzero(s < 0)

        for name, axis in (("enabled", 0), ("masks", 1), ("domains", 1)):
            grid[name] = _mirror(grid[name], axis, cells, mirrored).tolist()
        first, last = (_mirror(grid[k], 0, cells, mirrored) for k in ("first", "last"))
        grid["first"] = np.where(s > 0, first, cells - 1 - last).tolist()
        grid["last"] = np.where(s > 0, last, cells - 1 - first).tolist()
    return new


@pytest.mark.parametrize("signs", [None, (1, 1, 1), (-1, 1, 1), (1, -1, -1), (-1, -1, -1)])
def test_matlab_reference_is_current(signs, monkeypatch):
    """matlab/tests/reference_reduced_control.json matches what the Python code computes now
    (run_reduced_control_tests.m compares MATLAB with it), whatever signs the singular vectors
    have: those of this machine (None) and four choices."""
    if signs is not None:
        from ddma.methods import reduction

        svd = reduction.la.svd

        def signed(a, *args, **kwargs):
            out = svd(a, *args, **kwargs)
            if not isinstance(out, tuple):
                return out
            U, sv, Vt = (v.copy() for v in out)
            flip = np.sign(U[np.abs(U).argmax(axis=0), np.arange(U.shape[1])])[:3] * signs
            U[:, :3] *= flip
            Vt[:3] *= flip[:, None]
            return U, sv, Vt

        monkeypatch.setattr(reduction.la, "svd", signed)
    import json
    from importlib import util
    from pathlib import Path

    ref = Path(__file__).resolve().parent.parent / "matlab" / "tests"
    spec = util.spec_from_file_location(
        "make_reference_reduced_control", ref / "make_reference_reduced_control.py"
    )
    mod = util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    new = json.loads(json.dumps(mod.reference()))
    saved = json.loads((ref / "reference_reduced_control.json").read_text())
    _assert_same_tree(_with_signs_of(new, saved), saved)


def _joint_run_check(res, W, n, rng, interface=None):
    """Sample joint runs (vertex inputs in U, vertex disturbances) of the plant and the
    reduced model and check the reduction step's output condition at every step: the
    deviation lies in the per-step error range (AtStep(Deviation()) with the PerStep
    precision), and the abstract initial state is in the abstract initial set."""
    step1, step2 = res.as_abstraction()
    conc, abst, rel = step1.concrete, step1.abstract, step1.relation
    model, U, X0 = res.model, res.info["U"], res.info["X0"]
    N = conc.horizon
    for _ in range(n):
        x0 = rng.uniform(X0.lo, X0.hi)
        z, zh = (0, x0), (0, model.pair(x0))
        assert conc.initial.contains(z) and abst.initial.contains(zh)
        for k in range(N + 1):
            assert rel.output_match.matches(conc.output(z), abst.output(zh), rel.precision)
            if k == N:
                break
            u_hat = np.where(rng.random(U.lo.size) < 0.5, U.lo, U.hi)
            u = rel.interface.concrete_inputs(z, zh, u_hat)
            w = np.where(rng.random(W.lo.size) < 0.5, W.lo, W.hi)
            z, zh = conc.step(z, u, w), abst.step(zh, u_hat)
        with pytest.raises(ValueError):
            conc.step(z, u, w)  # no transition at the horizon
    return step1, step2


def test_reduction_record_family(bas):
    from ddma.core import AtStep, Deviation, PerStep, SameInput, summarize_record

    s, X0, U, W = bas.system, bas.sets["X0"], bas.sets["U"], bas.sets["W"]
    safe = bas.spec.sets["safe_output"]
    res = control_through_reduction(
        s, X0, U, W, safe, 6, order=2, cells=(20, 20), inputs=np.linspace(15, 22, 8)[:, None]
    )
    step1, step2 = _joint_run_check(res, W, 100, np.random.default_rng(5))
    r = step1.relation
    assert isinstance(r.output_match, AtStep) and isinstance(r.output_match.inner, Deviation)
    assert isinstance(r.precision.epsilon, PerStep) and r.precision.epsilon.horizon == 6
    assert isinstance(r.interface, SameInput) and r.left == "abstract"
    assert step1.guarantee.status == "new_unproven" and "R-0036" in step1.guarantee.results
    assert step2.relation.kind == "feedback_refinement"
    summ = summarize_record((step1, step2))
    assert summ.relations == ("alternating_simulation", "feedback_refinement")
    elo, ehi = res.error
    assert np.array_equal(r.precision.epsilon.at(3).lo, elo[3])  # exactly what was computed
    assert step1.concrete.base.disturbance.support is res.info["W"]
    xh = np.array([0.3, -0.2])  # the two steps share the reduced model's output
    assert np.allclose(step1.abstract.base.output_map(xh), step2.concrete.output_map(xh))
    # a smaller disturbance box than the plant's: the record's plant uses that box
    c = 0.5 * (W.lo + W.hi)
    Ws = Box(c - 0.25 * (W.hi - W.lo), c + 0.25 * (W.hi - W.lo))
    res2 = control_through_reduction(
        s, X0, U, Ws, safe, 6, order=2, cells=(20, 20), inputs=np.linspace(15, 22, 8)[:, None]
    )
    st, _ = _joint_run_check(res2, Ws, 50, np.random.default_rng(7))
    assert np.array_equal(st.concrete.base.disturbance.support.hi, Ws.hi)


def test_measured_reduction_record(bas):
    from ddma.methods.reduced_control import MeasuringInterface, control_through_reduction_measured

    s, X0, U, W = bas.system, bas.sets["X0"], bas.sets["U"], bas.sets["W"]
    safe = bas.spec.sets["safe_output"]
    res = control_through_reduction_measured(
        s, X0, U, W, safe, 6, order=2, cells=(20, 20), inputs=8
    )
    step1, _ = _joint_run_check(res, W, 100, np.random.default_rng(6))
    assert isinstance(step1.relation.interface, MeasuringInterface)
    assert "R-0038" in step1.guarantee.results
    assert np.all(np.isinf(step1.concrete.input_space.lo))  # U kept by the controller
    with pytest.raises(ValueError):
        full_state_horizon(
            s, X0, U, W, safe, 2, cells=(2,) * 7, inputs=np.linspace(15, 22, 2)[:, None]
        ).as_abstraction()
