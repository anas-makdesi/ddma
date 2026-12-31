"""Tests of data-driven reachability with matrix zonotopes (Alanwar et al. 2023, Algs. 1-3;
ddma.methods.matrix_zonotope_reachability)."""

from __future__ import annotations

import copy
import pickle

import numpy as np
import pytest

from ddma.core import Box, ConstrainedMatrixZonotope, ConstrainedZonotope, MatrixZonotope, Zonotope
from ddma.core.bound.data import TransitionData
from ddma.methods.matrix_zonotope_reachability import (
    ConstrainedMatrixZonotopeOracle,
    MatrixZonotopeOracle,
    consistent_models,
    consistent_models_constrained,
    data_columns,
    noise_zonotope,
    reach_step,
    reachable_sets,
    with_side_information,
)

A2 = np.array([[0.9, 0.2], [-0.1, 0.8]])
B2 = np.array([[0.1], [0.3]])
W2 = Zonotope(np.zeros(2), 0.01 * np.eye(2))
X0 = Zonotope(np.array([1.0, -1.0]), 0.1 * np.eye(2))
U2 = Zonotope(np.array([0.5]), np.array([[0.2]]))


def _data(rng, T=40, A=A2, B=B2, W=W2, noise=True):
    X = rng.uniform(-2, 2, size=(T, A.shape[0]))
    U = rng.uniform(-1, 1, size=(T, B.shape[1]))
    w = W.sample(rng, T) if noise else np.zeros((T, A.shape[0]))
    return X, U, X @ A.T + U @ B.T + w


def test_data_columns_accepts_transition_data_and_arrays():
    rng = np.random.default_rng(0)
    X, U, Xn = _data(rng, 10)
    a = data_columns(TransitionData(X, U, Xn))
    b = data_columns(X, U, Xn)
    for p, q in zip(a, b):
        np.testing.assert_array_equal(p, q)
    assert a[0].shape == (2, 10) and a[1].shape == (1, 10)


def test_noise_zonotope_forms():
    assert noise_zonotope(Box([-1, -2], [1, 2])).n_generators == 2
    Z = noise_zonotope(([-1, 0], [1, 0]))
    np.testing.assert_allclose(Z.radius(), [1, 0])
    assert noise_zonotope(None, 3).n_generators == 0
    with pytest.raises(ValueError):
        noise_zonotope(None)


@pytest.mark.parametrize("seed", range(5))
def test_true_model_in_every_model_set(seed):
    """Lemma 1, Thm. 2's proof, Thm. 3's proof: the true [A B] lies in M_Sigma, N_Sigma, N_s."""
    rng = np.random.default_rng(seed)
    X, U, Xn = _data(rng, 30)
    AB = np.hstack([A2, B2])
    M = consistent_models(X, W2, U, Xn)
    N = consistent_models_constrained(X, W2, U, Xn)
    assert isinstance(M, MatrixZonotope) and M.shape == (2, 3)
    assert M.n_generators == 2 * 30
    assert M.contains(AB) and N.contains(AB)
    # N has M's centre and generators: a subset of M (constraints on the same factors)
    np.testing.assert_array_equal(N.center, M.center)
    np.testing.assert_array_equal(N.generators, M.generators)
    R = np.array([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    Ns = with_side_information(N, np.eye(2), np.zeros((2, 3)), R)
    assert Ns.contains(AB)


def test_sign_of_the_noise_generators_matters_with_constraints():
    """X+ - N_w (eq. (27)) needs the generators -G_i H^+: with +G_i H^+ (a slip in the
    authors' code, finding F-188) the constrained set loses the true model."""
    rng = np.random.default_rng(0)
    X, U, Xn = _data(rng, 30)
    AB = np.hstack([A2, B2])
    N = consistent_models_constrained(X, W2, U, Xn)
    slip = ConstrainedMatrixZonotope(N.center, -N.generators, N.A, N.b)
    assert N.contains(AB) and not slip.contains(AB)
    M = consistent_models(X, W2, U, Xn)  # no constraints: the sign is irrelevant
    assert MatrixZonotope(M.center, -M.generators).contains(AB)


def test_constrained_set_is_smaller():
    rng = np.random.default_rng(3)
    X, U, Xn = _data(rng, 30)
    M = consistent_models(X, W2, U, Xn)
    N = consistent_models_constrained(X, W2, U, Xn)
    mlo, mhi = M.interval_matrix()
    nlo, nhi = N.interval_matrix()
    assert np.all(nlo >= mlo - 1e-9) and np.all(nhi <= mhi + 1e-9)
    assert np.sum(nhi - nlo) < 0.9 * np.sum(mhi - mlo)


def test_side_information_bounds_entries():
    """With Q = I, Y = 0 every model of N_s has |[A B]_ij| <= R_ij (eq. (32))."""
    rng = np.random.default_rng(4)
    X, U, Xn = _data(rng, 30)
    N = consistent_models_constrained(X, W2, U, Xn)
    R = np.array([[1.0, 0.25, 1.0], [0.15, 1.0, 1.0]])
    Ns = with_side_information(N, np.eye(2), np.zeros((2, 3)), R)
    lo, hi = Ns.interval_matrix()
    assert np.all(hi <= R + 1e-5) and np.all(lo >= -R - 1e-5)
    # an entry with R = 0 adds no factor
    R0 = R.copy()
    R0[0, 1] = 0.0
    Y0 = np.zeros((2, 3))
    Y0[0, 1] = A2[0, 1]  # known exactly
    N0 = with_side_information(N, np.eye(2), Y0, R0)
    assert N0.n_generators == Ns.n_generators - 1
    with pytest.raises(ValueError, match="contradicts"):  # the entry is 0.2, not 0
        with_side_information(N, np.eye(2), np.zeros((2, 3)), R0)
    with pytest.raises(ValueError):
        with_side_information(N, np.eye(2), np.zeros((2, 3)), -R)
    with pytest.raises(ValueError):
        with_side_information(N, np.eye(3), np.zeros((2, 3)), R)


def test_rank_condition_is_checked():
    rng = np.random.default_rng(1)
    X, U, Xn = _data(rng, 30)
    U = np.zeros_like(U)  # no input excitation: [X; U] loses rank
    with pytest.raises(ValueError, match="full row rank"):
        consistent_models(X, W2, U, Xn)
    with pytest.raises(ValueError, match="full row rank"):
        consistent_models_constrained(X, W2, U, Xn)


def test_inconsistent_data_are_refused():
    """Data of a nonlinear system with a noise bound far too small: no noise matrix explains
    them, which the constrained set detects."""
    rng = np.random.default_rng(2)
    X, U, _ = _data(rng, 30)
    Xn = X @ A2.T + U @ B2.T + 0.5 * np.sin(3 * X)
    with pytest.raises(ValueError, match="inconsistent"):
        consistent_models_constrained(X, Zonotope(np.zeros(2), 1e-6 * np.eye(2)), U, Xn)


def test_noise_free_data_give_the_true_model():
    rng = np.random.default_rng(5)
    X, U, Xn = _data(rng, 20, noise=False)
    M = consistent_models(X, None, U, Xn)
    assert M.n_generators == 0
    np.testing.assert_allclose(M.center, np.hstack([A2, B2]), atol=1e-12)


def _true_runs(rng, steps, n_runs=300):
    """States of sampled runs of the true system from X0 with inputs in U2, noise in W2."""
    x = X0.sample(rng, n_runs)
    out = [x]
    for _ in range(steps):
        u = U2.sample(rng, n_runs)
        x = x @ A2.T + u @ B2.T + W2.sample(rng, n_runs)
        out.append(x)
    # the corners of the noise and input sets too (the extremes of the reachable set)
    return out


@pytest.mark.parametrize("which", ["1", "2", "3"])
def test_reachable_sets_contain_sampled_runs(which):
    """Thms. 1-3: every run of the true system stays in the computed sets."""
    rng = np.random.default_rng(11)
    X, U, Xn = _data(rng, 25)
    if which == "1":
        models = consistent_models(X, W2, U, Xn)
    else:
        models = consistent_models_constrained(X, W2, U, Xn)
        if which == "3":
            models = with_side_information(models, np.eye(2), np.zeros((2, 3)), np.ones((2, 3)))
    res = reachable_sets(models, X0, U2, W2, 3, order=20)
    assert res.steps == 3 and res.info["algorithm"] == which
    assert res.guarantee.claim.horizon == 3
    assert "R-0088" in res.guarantee.results
    runs = _true_runs(np.random.default_rng(12), 3)
    for k in range(1, 4):
        S = res.sets[k]
        if isinstance(S, ConstrainedZonotope):
            # the box hull (linear programs) plus a few exact membership tests
            lo, hi = res.interval_hulls()
            assert np.all(runs[k] >= lo[k] - 1e-7) and np.all(runs[k] <= hi[k] + 1e-7)
            assert all(S.contains(x, tol=1e-7) for x in runs[k][:10])
        else:
            assert np.all(S.contains(runs[k], exact=True))


def test_reach_step_matches_reachable_sets_and_takes_boxes():
    rng = np.random.default_rng(13)
    X, U, Xn = _data(rng, 25)
    M = consistent_models(X, W2, U, Xn)
    res = reachable_sets(M, X0, [U2, U2], W2, 2)
    R1 = reach_step(M, X0, U2, W2)
    assert R1 == res.sets[1]
    Rb = reach_step(M, Box(X0.center - 0.1, X0.center + 0.1), Box([0.3], [0.7]), W2)
    np.testing.assert_allclose(Rb.box_hull().lo, R1.box_hull().lo)
    # the output bounds are the support functions of C R_k
    lo, hi = res.output_bounds(np.array([[1.0, -1.0]]))
    h = res.sets[2].support(np.array([[1.0, -1.0], [-1.0, 1.0]]))
    assert hi[2, 0] == pytest.approx(h[0]) and lo[2, 0] == pytest.approx(-h[1])


def test_reduction_keeps_an_enclosure():
    rng = np.random.default_rng(14)
    X, U, Xn = _data(rng, 25)
    M = consistent_models(X, W2, U, Xn)
    full = reachable_sets(M, X0, U2, W2, 2)
    red = reachable_sets(M, X0, U2, W2, 2, order=5)
    assert red.sets[2].n_generators <= 10 < full.sets[2].n_generators
    D = np.random.default_rng(0).normal(size=(50, 2))
    assert np.all(red.sets[2].support(D) >= full.sets[2].support(D) - 1e-12)


def test_oracle_box_is_the_hull_of_the_one_step_zonotope():
    rng = np.random.default_rng(15)
    X, U, Xn = _data(rng, 25)
    M = consistent_models(X, W2, U, Xn)
    oracle = MatrixZonotopeOracle(M, W2, order=4)
    lo = rng.uniform(-1, 0, size=(6, 2))
    hi = lo + rng.uniform(0.05, 0.3, size=(6, 2))
    u = rng.uniform(-1, 1, size=(6, 1))
    ylo, yhi, sets = oracle.set_image(lo, hi, u)
    for k in range(6):
        cell = Zonotope.from_box(Box(lo[k], hi[k]))
        Z = M.times(cell.cartesian_product(Zonotope(u[k]))).minkowski_sum(W2)
        b = Z.box_hull()
        np.testing.assert_allclose(ylo[k], b.lo, atol=1e-12)
        np.testing.assert_allclose(yhi[k], b.hi, atol=1e-12)
        assert sets[k][0].n_generators <= 8
    # every true successor of a cell lies in the box
    x = rng.uniform(lo[0], hi[0], size=(200, 2))
    y = x @ A2.T + u[0] @ B2.T + W2.sample(rng, 200)
    assert np.all((y >= ylo[0] - 1e-12) & (y <= yhi[0] + 1e-12))
    assert oracle.assumption().results == ("R-0088",)
    with pytest.raises(ValueError):
        MatrixZonotopeOracle(consistent_models_constrained(X, W2, U, Xn), W2)


def test_paper_example_side_information_is_true():
    """Sec. VI-A: the printed side information holds for the printed model (eq. (56))."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "reproductions" / "tac2023_alanwar.py"
    spec = importlib.util.spec_from_file_location("tac2023_alanwar", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    A, B = mod.discretise()
    np.testing.assert_allclose(A, mod.A_56, atol=5e-5)
    np.testing.assert_allclose(B, mod.B_56, atol=5e-5)
    assert np.all(np.abs(np.hstack([A, B])) <= mod.R_SIDE)


@pytest.mark.parametrize(
    "entry, method",
    [
        ("thermal_two_zone", "ddma.matrix_zonotope.lti.safety"),
        ("thermal_two_zone", "ddma.matrix_zonotope.lti.constrained.safety"),
        ("dc_motor_pola", "ddma.matrix_zonotope.lti.constrained.safety"),
        ("building_bds01", "ddma.matrix_zonotope.lti"),
    ],
)
def test_harness_runs(entry, method):
    from ddma.comparison import compare

    r = compare(benchmarks=[entry], methods=[method], workers=1, raise_errors=True)
    (run,) = r.runs
    assert run.status == "ok", run.message
    if method.endswith("safety"):
        assert run.metrics["invariance_violation_rate"] == 0.0
        assert run.metrics["safe_set_fraction"] > 0.5
    else:
        assert run.metrics["proved_safe"] == 1.0
        assert run.metrics["wrong_verdict"] == 0.0
        assert run.metrics["looseness"] == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------- findings of the PR review


@pytest.mark.parametrize("seed", [*range(12), 36, 64, 82])
def test_reduced_sets_stay_enclosures_with_extreme_noise(seed):
    """Noise at the corners of Z_w and a row of [A B] known exactly leave almost one model:
    the constrained reduction must still return a superset, never the empty set."""
    r = np.random.default_rng(seed)
    n, g, T = 2, 2, 8
    A, B = r.normal(size=(n, n)) * 0.6, r.normal(size=(n, 1))
    Gw = 0.05 * r.normal(size=(n, g))
    X, U = r.normal(size=(T, n)), r.normal(size=(T, 1))
    beta = np.sign(r.normal(size=(T, g)))
    W = Zonotope(np.zeros(n), Gw)
    N = consistent_models_constrained(X, W, U, X @ A.T + U @ B.T + beta @ Gw.T)
    AB = np.hstack([A, B])
    N = with_side_information(N, [[1.0, 0.0]], AB[:1], np.zeros((1, 3)))
    S0, Us = Zonotope(np.ones(2), 0.1 * np.eye(2)), Zonotope([0.5], [[0.1]])
    sets = reachable_sets(N, S0, Us, W, 1, order=2).sets
    D = np.vstack([np.eye(2), -np.eye(2), r.normal(size=(8, 2))])
    exact = D @ (A @ S0.center + B @ Us.center)
    for M in (A @ S0.generators, B @ Us.generators, Gw):
        exact = exact + np.abs(D @ M).sum(axis=1)
    assert np.all(sets[1].support(D) >= exact - 1e-6)


def _names(reach):
    return [a.name for a in reach.guarantee.assumptions]


def test_guarantee_states_every_assumption_after_copies():
    rng = np.random.default_rng(1)
    X, U, Xn = _data(rng, 30)
    AB = np.hstack([A2, B2])
    N = consistent_models_constrained(X, W2, U, Xn)
    Ns = with_side_information(N, np.eye(2), AB, 0.1 * np.ones((2, 3)))
    Ns = with_side_information(Ns, [[1.0, 1.0]], np.zeros((1, 3)), 2 * np.ones((1, 3)))
    copies = (
        Ns,
        pickle.loads(pickle.dumps(Ns)),
        copy.deepcopy(Ns),
        type(Ns).from_dict(Ns.to_dict()),
    )
    for S in copies:
        out = reachable_sets(S, X0, U2, W2, 0)
        assert out.info["algorithm"] == "3"
        assert _names(out).count("side_information") == 2
        side = [a for a in out.guarantee.assumptions if a.name == "side_information"]
        np.testing.assert_allclose(side[0].parameters["Y"], AB)
    M = consistent_models(X, W2, U, Xn)
    assert "data_disturbance_bounds" not in _names(reachable_sets(M, X0, U2, W2, 1))
    # another noise bound for the analysis than for the data: two assumptions
    W = Zonotope(np.zeros(2), 0.1 * np.eye(2))
    out = reachable_sets(M, X0, U2, W, 1)
    a = {a.name: a for a in out.guarantee.assumptions}
    np.testing.assert_allclose(a["disturbance_bounds"].parameters["generators"], W.generators)
    np.testing.assert_allclose(a["data_disturbance_bounds"].parameters["generators"], W2.generators)
    assert "data_noise" in MatrixZonotopeOracle(M, W).assumption().parameters
    assert "data_noise" not in MatrixZonotopeOracle(M, W2).assumption().parameters
    # a set of models that does not come from data
    own = MatrixZonotope(AB, np.zeros((0, 2, 3)))
    assert "model_set" in _names(reachable_sets(own, X0, U2, W2, 1))


def test_noise_free_data_with_constraints_and_side_information():
    rng = np.random.default_rng(2)
    X, U, Xn = _data(rng, 20, noise=False)
    AB = np.hstack([A2, B2])
    N = consistent_models_constrained(X, None, U, Xn)
    assert N.n_generators == 0
    np.testing.assert_allclose(N.center, AB, atol=1e-12)
    Ns = with_side_information(N, np.eye(2), AB, 0.1 * np.ones((2, 3)))
    x = reachable_sets(Ns, X0.center, U2.center, None, 1).sets[1]
    np.testing.assert_allclose(x.box_hull().lo, A2 @ X0.center + B2 @ U2.center, atol=1e-6)
    with pytest.raises(ValueError, match="inconsistent"):
        consistent_models_constrained(X, None, U, Xn + 0.1 * rng.normal(size=Xn.shape))


@pytest.mark.parametrize("size", [1e-8, 1e-6, 1e-3, 1e3])
def test_size_of_the_noise_bound_does_not_matter(size):
    for seed in range(4):
        rng = np.random.default_rng(seed)
        X, U = rng.uniform(-2, 2, (30, 2)), rng.uniform(-1, 1, (30, 1))
        W = Zonotope(np.zeros(2), size * np.eye(2))
        w = W.sample(rng, 30)
        Xn = X @ A2.T + U @ B2.T + w
        N = consistent_models_constrained(X, W, U, Xn)
        # the noise that was there meets the constraints
        beta = (w / size).T.reshape(-1)
        assert np.abs(N.A @ beta - N.b).max() < 1e-5
        assert np.all(np.linalg.norm(N.A, axis=1) > 0.99)


def test_almost_rank_deficient_data_are_refused_whatever_the_units():
    rng = np.random.default_rng(5)
    X = rng.uniform(-1, 1, (20, 2))
    X[:, 1] = X[:, 0] + 1e-11 * rng.normal(size=20)
    U = rng.uniform(-1, 1, (20, 1))
    with pytest.raises(ValueError, match="rank"):
        consistent_models(X, None, U, X @ A2.T + U @ B2.T)
    S = np.diag([1e-6, 1e6])  # badly scaled units, well excited: accepted
    X = rng.uniform(-1, 1, (20, 2)) @ S
    A = S @ A2 @ np.linalg.inv(S)
    M = consistent_models(X, None, U, X @ A.T + U @ (S @ B2).T)
    np.testing.assert_allclose(M.center[:, :2], A, rtol=1e-9)


def test_input_lists_and_steps_are_checked():
    rng = np.random.default_rng(6)
    X, U, Xn = _data(rng, 30)
    M = consistent_models(X, W2, U, Xn)
    assert reachable_sets(M, X0, [U2, U2], W2, 2).steps == 2
    with pytest.raises(ValueError, match="lists 1 input"):
        reachable_sets(M, X0, [U2], W2, 2)
    with pytest.raises(ValueError, match="tuple"):
        reachable_sets(M, X0, (np.array([0.0]), np.array([1.0])), W2, 1)
    with pytest.raises(ValueError, match="steps"):
        reachable_sets(M, X0, U2, W2, -1)


def test_recipes_refuse_a_constant_term():
    """x+ = A x + B u + c with c != 0 is not of the form of eq. (22)."""
    import dataclasses

    import ddma.benchmarks as benchmarks
    from ddma.catalogue._knowledge import _linear
    from ddma.methods import matrix_zonotope_reachability_recipe as recipe

    b = benchmarks.get("thermal_two_zone")
    assert _linear(b).offset is None
    s = b.system
    shifted = dataclasses.replace(s, c=np.array([0.2, 0.1]))
    k = _linear(dataclasses.replace(b, system=shifted))
    np.testing.assert_array_equal(k.offset, [0.2, 0.1])
    assert "offset" not in repr(k)
    old = recipe.knowledge
    try:
        recipe.knowledge = lambda view: k
        assert "constant term" in recipe._linear_with_noise_box(None)
    finally:
        recipe.knowledge = old


# ---------------------------------------------------------------- Alg. 2 as an oracle


def _box_oracle(N, W=W2, **kw):
    return ConstrainedMatrixZonotopeOracle(N, W, [-1, -1, -1], [1, 1, 1], **kw)


@pytest.mark.parametrize("which", ["2", "3"])
def test_constrained_oracle_bounds(which):
    """The box contains the one-step image under every model tried (the true one and
    extreme ones), lies inside the Prop. 2 hull at the nodes, and inside Alg. 1's box."""
    rng = np.random.default_rng(21)
    X, U, Xn = _data(rng, 25)
    N = consistent_models_constrained(X, W2, U, Xn)
    if which == "3":
        N = with_side_information(N, np.eye(2), np.zeros((2, 3)), np.ones((2, 3)))
    oracle = _box_oracle(N, nodes=3)
    c = np.array([[0.0, 1.0], [-1.0, 0.0], [0.3, -0.4]])
    r, u = np.array([0.1, 0.05]), np.array([[1.0], [0.0], [0.2]])
    ylo, yhi = oracle.box_image(c - r, c + r, u)
    # models at the ends of random directions of the constrained set, and the true one
    Z = N.as_constrained_zonotope()
    models = [np.hstack([A2, B2])]
    from ddma.core.geometry.constrained_zonotope import _linprog

    for d in rng.normal(size=(12, Z.dim)):
        _, beta, _ = _linprog(-(d @ Z.generators), A_eq=Z.A, b_eq=Z.b)
        models.append((Z.center + Z.generators @ beta).reshape(2, 3, order="F"))
    for k in range(3):
        x = np.vstack([c[k] + r * s for s in ([1, 1], [1, -1], [-1, 1], [-1, -1])])
        z = np.hstack([x, np.repeat(u[k : k + 1], 4, axis=0)])
        for M in models:
            y = z @ M.T
            assert np.all(y - 0.01 >= ylo[k] - 1e-7) and np.all(y + 0.01 <= yhi[k] + 1e-7)
    for k in range(2):  # centres at nodes: no interpolation
        b = reach_step(N, Box(c[k] - r, c[k] + r), u[k], W2).box_hull()
        assert np.all(ylo[k] >= b.lo - 1e-6) and np.all(yhi[k] <= b.hi + 1e-6)
    alo, ahi = MatrixZonotopeOracle(consistent_models(X, W2, U, Xn), W2).box_image(c - r, c + r, u)
    assert np.all(ylo[:2] >= alo[:2] - 1e-9) and np.all(yhi[:2] <= ahi[:2] + 1e-9)


def test_constrained_oracle_interpolation_is_an_upper_bound():
    rng = np.random.default_rng(22)
    X, U, Xn = _data(rng, 25)
    N = consistent_models_constrained(X, W2, U, Xn)
    coarse, fine = _box_oracle(N, nodes=2), _box_oracle(N, nodes=5)
    z = rng.uniform(-1, 1, size=(15, 3))
    c, u = z[:, :2], z[:, 2:]
    S = N.as_constrained_zonotope()
    for oracle in (coarse, fine):
        ylo, yhi = oracle.box_image(c, c, u)
        for k in range(len(z)):
            for i in range(2):  # the support of {(X z)_i : X in N}, one linear program
                E = np.zeros((2, 3))
                E[i] = z[k]
                d = E.reshape(-1, order="F")
                assert yhi[k, i] >= S.support(d)[0] + 0.01 - 1e-9
                assert ylo[k, i] <= -S.support(-d)[0] - 0.01 + 1e-9
    wide = np.subtract(*coarse.box_image(c, c, u)[::-1])
    narrow = np.subtract(*fine.box_image(c, c, u)[::-1])
    assert np.all(narrow <= wide + 1e-9) and narrow.sum() < wide.sum()


def test_constrained_oracle_without_noise_or_constraints():
    rng = np.random.default_rng(23)
    X, U, Xn = _data(rng, 20, noise=False)
    none = Zonotope(np.zeros(2))
    c, r, u = np.array([[0.2, 0.1]]), 0.05, np.array([[0.3]])
    N = consistent_models_constrained(X, none, U, Xn)  # one model
    ylo, yhi = _box_oracle(N, none).box_image(c - r, c + r, u)
    y, rad = c @ A2.T + u @ B2.T, r * np.abs(A2).sum(axis=1)
    np.testing.assert_allclose(ylo, y - rad, atol=1e-10)
    np.testing.assert_allclose(yhi, y + rad, atol=1e-10)
    # no constraints: the box of Alg. 1 at the nodes
    X, U, Xn = _data(rng, 20)
    M = consistent_models(X, W2, U, Xn)
    z, w = np.array([[1.0, -1.0]]), np.array([[1.0]])
    a = _box_oracle(M).box_image(z - r, z + r, w)
    b = MatrixZonotopeOracle(M, W2).box_image(z - r, z + r, w)
    np.testing.assert_allclose(a, b, atol=1e-12)


def test_constrained_oracle_checks_its_arguments():
    rng = np.random.default_rng(24)
    X, U, Xn = _data(rng, 20)
    N = consistent_models_constrained(X, W2, U, Xn)
    with pytest.raises(ValueError, match="nodes"):
        _box_oracle(N, nodes=1)
    with pytest.raises(ValueError, match="z_lo"):
        ConstrainedMatrixZonotopeOracle(N, W2, [0, 0], [1, 1])
    with pytest.raises(ValueError, match="outside"):
        _box_oracle(N).box_image([[1.5, 0]], [[1.7, 0.1]], [[0.0]])
    side = with_side_information(N, np.eye(2), np.zeros((2, 3)), np.ones((2, 3)))
    given = _box_oracle(side).assumption()
    assert "side_information" in given.parameters and given.results == ("R-0088", "R-0093")
    assert "side_information" not in _box_oracle(N).assumption().parameters


def test_oracle_assumption_of_models_given_by_hand():
    """Models not built from data by ddma: that they contain the true one is an assumption."""
    M = MatrixZonotope(np.hstack([A2, B2]), 0.01 * np.ones((1, 2, 3)))
    for oracle in (MatrixZonotopeOracle(M, W2), _box_oracle(M)):
        assert "given set of models" in oracle.assumption().statement
    rng = np.random.default_rng(25)
    X, U, Xn = _data(rng, 20)
    given = MatrixZonotopeOracle(consistent_models(X, W2, U, Xn), W2).assumption()
    assert "built from such data" in given.statement


def test_constrained_safety_with_a_finite_input_set():
    """Finite input sets have no bounds of their own: the box of the linear programs comes
    from the points."""
    from types import SimpleNamespace

    from ddma.core import FiniteSet
    from ddma.methods import matrix_zonotope_reachability_recipe as recipe

    rng = np.random.default_rng(26)
    data = _data(rng, 60)
    N = consistent_models_constrained(data[0], W2, data[1], data[2])
    X = Box([-1, -1], [1, 1])
    view = SimpleNamespace(
        sets={"X": X, "U": FiniteSet([[-1.0], [0.0], [1.0]])},
        spec=SimpleNamespace(sets={"safe": X}),
        n_x=2,
    )
    ctx = SimpleNamespace(budget=SimpleNamespace(cells=6, options={}))
    seen = {}

    def outcome(view, ctx, oracle, T, name, note):
        seen["box"] = (oracle.z_lo.tolist(), oracle.z_hi.tolist())

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(recipe, "_models", lambda *a, **k: (N, W2, 60))
        mp.setattr(recipe, "_safety_outcome", outcome)
        recipe._lti_constrained_safety(view, ctx)
    assert seen["box"] == ([-1, -1, -1], [1, 1, 1])


@pytest.mark.parametrize("ties", [False, True])
def test_constraints_do_not_depend_on_the_basis_of_the_svd(monkeypatch, ties):
    """Equal singular values leave the basis open; every choice gives the same constraints."""
    from ddma.methods.matrix_zonotope_reachability import _compress

    rng = np.random.default_rng(3)
    rows = np.linalg.qr(rng.normal(size=(12, 4)))[0].T
    if ties:  # as with two states and equal noise: all pivots come in pairs
        rows = np.kron(np.linalg.qr(rng.normal(size=(6, 2)))[0].T, np.eye(2))
    A, b = 0.01 * rows, 0.01 * rows @ rng.uniform(-1, 1, 12)
    A0, b0, residual = _compress(A, b)
    assert residual < 1e-15
    np.testing.assert_allclose(A0 @ A0.T, np.eye(4), atol=1e-13)
    np.testing.assert_allclose(A0.T @ A0, rows.T @ rows, atol=1e-13)  # the same row space
    svd, turn = np.linalg.svd, np.linalg.qr(rng.normal(size=(4, 4)))[0]

    def turned(M, **kw):
        U, s, Vt = svd(M, **kw)
        np.testing.assert_allclose(s, s[0])
        return U @ turn.T, s, turn @ Vt

    monkeypatch.setattr(np.linalg, "svd", turned)
    A1, b1, _ = _compress(A, b)
    np.testing.assert_allclose(A1, A0, atol=1e-13)
    np.testing.assert_allclose(b1, b0, atol=1e-13)
