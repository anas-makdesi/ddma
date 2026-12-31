"""The two methods that keep their papers' lazy algorithms give the controllers of the shared
finite-transition contract (:mod:`ddma.core.finite_model.finite`) wherever the papers claim
equality.

Ivanova, Saoud and Girard 2022 (``ivanova2022lazy``), :mod:`ddma.methods.lazy_monotone`:

- Thms. 3-5 (with Algs. 1-2 and Thm. 2): the lazy algorithms return the maximal safety
  controller :math:`C^*` of the transition system they run on, the upper-sparse abstraction
  (Sec. 7.3). :math:`C^*` is the textbook one (Sec. 5.1, Alg. 2 and eq. (3)), which is the
  contract's :meth:`~ddma.core.FiniteTransitions.safety` (winning set and allowed pairs).
- Prop. 8 (input-state monotone system, lower-closed safe set) and Cor. 4 (state monotone
  only): the maximal safety controller of the box abstraction (Sec. 7.2.2) coincides with
  that of the upper-sparse abstraction. So the lazy controller is also the contract's fixed
  point on the full box abstraction.

Convention: in the source's setting (Def. 7, f : X x U x D -> X) every box-abstraction pair
has a successor, so eq. (3) and the contract agree. ddma's f may leave the grid box: it
projects across the lower sides (p o f, R-0025) and disables a pair that leaves through an
upper side, which the contract never allows (enab = nonempty successors,
`tabuada2009verification` Sec. 1.1). Reading a disabled pair as a move to a top sink outside
the safe set keeps the system monotone with max Delta = {top}, so Prop. 8 and Cor. 4 still
apply [elementary]. Repeated input points (one test) make the input order a preorder,
outside the source's hypotheses: that test is a ddma robustness check.

Hsu, Majumdar, Mallik and Schmuck (``hsu2018lazy``, arXiv:1804.02722v2),
:mod:`ddma.methods.multilayer`:

- Thms. 1-4: EagerSafe, LazySafe, EagerReach_m and LazyReach_m are sound and complete
  w.r.t. layer 1 (the finest layer, ddma's layer 0), Sec. 2.3: the controller domain
  contains the domain of every layer-1 controller. With one layer, soundness and
  completeness together say the domain IS the maximal layer-1 domain, i.e. the contract's
  fixed point on layer 0 (safety: ``safety``; reach-avoid: ``reach_avoid``, the source's
  Reach_inf, eqs. (11)-(12), whose step index is the contract's ``value``). With more layers
  only containment is claimed (Sec. 3.2 also says EagerSafe "produces the same result" as
  single-layer safety; ddma's DC-DC run gives a strictly larger domain, literature erratum
  88), so containment is what is tested there. Caveats on these theorems are logged as
  literature errata 86 (Assumption 1 false as stated) and 89 (coarsest-layer choice, major);
  neither affects the sets compared here.
- Proof of Thm. 4 (appendix): LazyReach_m and EagerReach_m recurse to the same depth on the
  same layers and win the same cells at every depth ("for all d, B^d = B-bar^d"), so the
  per-layer domains agree.
- ddma conventions, not paper claims, also checked: the input kept per cell is the first
  allowed one (the source only says "choosing one input", eq. (14)); ranks record (call,
  step); and, for reach-avoid, lazy and eager also agree on ranks and inputs (each won cell
  has its full outgoing transitions, proof of Thm. 4 point (b), and inputs are chosen
  deterministically) [elementary]. LazySafe and EagerSafe giving the same domain for L > 1
  is ddma's reading of the frontier argument before Thm. 3 ("Thm. 1 directly transfers"),
  not a stated result; lazy refines only where needed, so the per-layer split differs and
  is not compared.
"""

import numpy as np
import pytest
from test_lazy_monotone import SIGMA, W, _solver
from test_lazy_monotone import A as A_LIN
from test_multilayer import _integrator, _reach_problem

from ddma.core import PartitionHierarchy
from ddma.core.finite_model.finite import DeterministicTransitions, IndexBoxTransitions
from ddma.methods.lazy_monotone import LazyMonotoneSafety, MonotoneCornerModel
from ddma.methods.multilayer import (
    MultiLayerAbstraction,
    multilayer_reach_avoid,
    multilayer_safety,
)


# ---------------------------------------------------------------- Ivanova et al. 2022
def _upper_sparse(s: LazyMonotoneSafety) -> DeterministicTransitions:
    """The upper-sparse abstraction (Sec. 7.3) as a contract object: one successor per pair,
    the cell of the projected upper-corner image, -1 where disabled."""
    allq = np.arange(s.X.n_cells)
    succ = np.stack([s.successor_cell(allq, p) for p in range(len(s.inputs))], axis=1)
    return DeterministicTransitions(succ)


def _box(s: LazyMonotoneSafety) -> IndexBoxTransitions:
    """The box abstraction (Sec. 7.2.2) as an eager contract object, from the same
    :meth:`~LazyMonotoneSafety.pair_boxes` the record uses."""
    nq, npi = s.X.n_cells, len(s.inputs)
    Q, P = np.divmod(np.arange(nq * npi), npi)
    ok, f, la = s.pair_boxes(Q, P)
    return IndexBoxTransitions(
        s.shape, ok.reshape(nq, npi), f.reshape(nq, npi, -1), la.reshape(nq, npi, -1)
    )


def _check_ivanova(make):
    """Lazy controller (Algs. 1-3) = contract fixed point on the upper-sparse abstraction
    (Thms. 3-5) = contract fixed point on the box abstraction (Prop. 8 / Cor. 4)."""
    s = make()
    r = s.solve()
    assert r.domain.any() and not r.allowed[r.domain].all()  # the controller restricts
    ref = make()
    safe = ref.safe_cells()
    for T in (_upper_sparse(ref), _box(ref)):
        res = T.safety(safe)
        assert np.array_equal(r.domain, res.winning)
        assert np.array_equal(r.allowed, res.allowed)
    # the on-demand form the record exposes (pointer scan) gives the same winning set
    lazy_T = make().as_abstraction().abstract.finite_transitions()  # fresh: fills its own cache
    assert np.array_equal(lazy_T.safety(safe).winning, r.domain)
    return r


@pytest.mark.parametrize("input_monotone", [True, False])
@pytest.mark.parametrize("n", [6, 12])
def test_ivanova_lazy_equals_contract(input_monotone, n):
    """2-D linear system, orthant order (+1, -1), one input; LISM (Thm. 5, Prop. 8) and
    state monotone only (Thm. 3, Cor. 4)."""
    _check_ivanova(lambda: _solver(n=n, input_monotone=input_monotone))


def test_ivanova_partial_input_order_equals_contract():
    """Two input coordinates with the componentwise order (Alg. 3 with incomparable
    inputs)."""
    import itertools

    from ddma import RectangularPartition

    B2 = np.array([[0.5, 0.1], [-0.3, -0.1]])

    def step2(x, u, w):
        return x @ A_LIN.T + u @ B2.T + w

    model = MonotoneCornerModel(step2, 2, 2, state_signs=SIGMA, w_lower=[-W, W], w_upper=[W, -W])
    X = RectangularPartition.uniform([-2.0, -1.0], [1.0, 2.0], [10, 10])
    U = np.array(list(itertools.product(np.linspace(-1, 1, 4), np.linspace(-1, 1, 3))))
    _check_ivanova(lambda: LazyMonotoneSafety(model, X, U, [-np.inf, -1.0], [1.0, np.inf]))


def test_ivanova_repeated_inputs_equal_contract():
    U = np.array([[-1.0], [-1.0], [0.0], [1.0]])
    _check_ivanova(lambda: _solver(inputs=U))


def test_ivanova_cruise_control_equals_contract():
    """Sec. 8.2.1 (adaptive cruise control, 3 states, projection active at v = -dv), small
    grid."""
    from ddma import RectangularPartition
    from ddma.benchmarks import acc_force_ifac as acc

    n = 8
    dv = 30.0 / (n - 1)
    X = RectangularPartition(
        [
            np.linspace(-30, 0, n + 1),
            np.linspace(-100, -10, n + 1),
            np.r_[-dv, np.linspace(0, 30, n)],
        ]
    )
    model = MonotoneCornerModel(acc.dynamics, 3, 1, w_lower=[acc.F_MAX], w_upper=[acc.F_MIN])
    U = np.linspace(acc.F_MIN, acc.F_MAX, 6)[:, None]
    _check_ivanova(lambda: LazyMonotoneSafety(model, X, U, [-np.inf] * 3, [np.inf, -10.0, 30.0]))


# ---------------------------------------------------------------- Hsu et al. 2018
TAU_S = 0.25


def _unstable():
    """Safety example: x' = a (x - 1) + u + w on [0, 2]^2 with a = 0.5 (unstable around
    (1, 1)), inputs {-0.2, 0, 0.2}^2, |w_i| <= 0.05, sampled exactly with tau = 0.25; the
    outer cells cannot be kept, so the safety controller is not the whole safe set."""
    from ddma.methods.symbolic import LipschitzGrowthBound

    a = 0.5
    e = np.exp(a * TAU_S)

    def step(x, u, w):
        return 1.0 + e * (x - 1.0) + (e - 1.0) / a * u

    inputs = np.array([(p, q) for p in (-0.2, 0, 0.2) for q in (-0.2, 0, 0.2)], float)
    gb = LipschitzGrowthBound(a * np.eye(2), TAU_S, w_bar=[0.05, 0.05])
    return step, inputs, gb


def _layers(make, box_hi, eta, L):
    step, inputs, gb = make()
    return MultiLayerAbstraction(
        PartitionHierarchy.dyadic([0, 0], box_hi, eta, L), step, inputs, gb
    )


def _layer0(make, box_hi, eta) -> IndexBoxTransitions:
    """Layer 0 (the source's layer 1) fully computed, as a contract object."""
    A = _layers(make, box_hi, eta, 1)
    A.compute(0, np.ones(A.layers[0].n_cells, bool))
    return IndexBoxTransitions(A.shapes[0], A.enabled[0], A.first[0], A.last[0])


def _safety_problem(L):
    A = _layers(_unstable, [2, 2], 0.0625, L)
    c = A.layers[0].cell_boxes(np.arange(A.layers[0].n_cells))[0]
    safe = ~((c[:, 0] >= 0.75) & (c[:, 0] < 1.0) & (c[:, 1] < 0.5))  # a notch
    return A, safe


def _first_allowed(allowed):
    return np.where(allowed.any(axis=1), allowed.argmax(axis=1), -1)


@pytest.mark.parametrize("lazy", [False, True])
def test_hsu_one_layer_safety_equals_contract(lazy):
    """L = 1: sound + complete w.r.t. layer 1 (Thms. 1, 3) means the maximal safety
    domain. ddma convention: the input kept per cell is the contract's first allowed one."""
    A, safe = _safety_problem(1)
    ctrl = multilayer_safety(A, safe, lazy=lazy)
    ref = _layer0(_unstable, [2, 2], 0.0625).safety(safe)
    assert 0 < ref.winning.sum() < safe.sum()
    assert np.array_equal(ctrl.domain, ref.winning)
    assert np.array_equal(ctrl.inputs[0], _first_allowed(ref.allowed))


@pytest.mark.parametrize("L", [2, 3])
def test_hsu_layered_safety_contains_contract(L):
    """L > 1: complete w.r.t. layer 1 (Thms. 1, 3): the layered domain contains the
    contract's layer-0 domain; eager and lazy domains agree (ddma's reading of the frontier
    argument before Thm. 3, not a stated result)."""
    ref = _layer0(_unstable, [2, 2], 0.0625).safety(_safety_problem(1)[1]).winning
    doms = []
    for lazy in (False, True):
        A, safe = _safety_problem(L)
        ctrl = multilayer_safety(A, safe, lazy=lazy)
        assert ctrl.verify()
        assert np.all(ref <= ctrl.domain) and np.all(ctrl.domain <= safe)
        doms.append(ctrl.domain)
    assert np.array_equal(*doms)


@pytest.mark.parametrize("avoid_check", [False, True])
@pytest.mark.parametrize("lazy", [False, True])
def test_hsu_one_layer_reach_equals_contract(lazy, avoid_check):
    """L = 1: the layered reach-avoid controller is Reach_inf on layer 1 (eqs. (11)-(12)),
    i.e. the contract's reach_avoid: same domain and step index. ddma conventions: rank =
    2^32 + step, and the input kept is the first one whose successors all have a smaller
    value."""
    A, target, avoid = _reach_problem(1, avoid_check)
    ctrl = multilayer_reach_avoid(A, target, ~avoid, m=2, lazy=lazy)
    ref = _layer0(_integrator, [4, 4], 0.125).reach_avoid(target & ~avoid, avoid)
    assert ref.winning.sum() > target.sum()
    assert np.array_equal(ctrl.domain, ref.winning)
    won = ctrl.domains[0]  # cells won by the fixed point (the target is not in it)
    assert np.array_equal(won, ref.winning & ~(target & ~avoid))
    assert np.array_equal(ctrl.ranks[0][won] - 2.0**32, ref.value[won])  # call 1, step k
    assert np.array_equal(ctrl.inputs[0][won], _first_allowed(ref.allowed)[won])


@pytest.mark.parametrize("m", [1, 2, 3])
@pytest.mark.parametrize("avoid_check", [False, True])
def test_hsu_layered_reach_lazy_equals_eager_per_layer(m, avoid_check):
    """L = 3: LazyReach_m and EagerReach_m win the same cells at every recursion depth
    (proof of Thm. 4), so per-layer domains agree; ranks (call, step) and inputs agree too
    (ddma consequence, see the module docstring); both contain the contract's layer-0
    reach-avoid domain (completeness, Thms. 2, 4)."""
    out = []
    for lazy in (False, True):
        A, target, avoid = _reach_problem(3, avoid_check)
        out.append(multilayer_reach_avoid(A, target, ~avoid, m=m, lazy=lazy))
    e, z = out
    assert e.stats["calls"] == z.stats["calls"]
    for k in range(3):
        assert np.array_equal(e.domains[k], z.domains[k])
        assert np.array_equal(e.ranks[k], z.ranks[k])
        assert np.array_equal(e.inputs[k][e.domains[k]], z.inputs[k][z.domains[k]])
    ref = _layer0(_integrator, [4, 4], 0.125).reach_avoid(target & ~avoid, avoid).winning
    assert np.all(ref <= e.domain)
