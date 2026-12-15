"""Upper- and lower-sparse abstractions (Saoud et al. 2026, eqs. (6), (7), Thms. 2, 3)."""

import numpy as np
import pytest

from ddma import RectangularPartition, core
from ddma.methods.sparse_monotone import (
    GridAndBelow,
    MonotoneMap,
    OpenBelowGrid,
    SparsePair,
    precision_from_cells,
)

# ---------------------------------------------------------------- scalar example
# x+ = 2 x + u + d, u in [-1, 1], d in [0, 0.2] (or a union of two intervals), safe x <= 1,
# X = (-inf, 1]. Worst d is the top of each interval; the best input is u = -1. From x the
# run x_{k+1} = 2 x_k - 1 + d_top stays <= 1 forever iff x <= x* = (1 - d_top) (fixed point of
# x = 2x - 1 + d_top) [elementary]; so the exact maximal safe set is (-inf, x*].


def _scalar(intervals):
    f = lambda x, u, d: 2.0 * x + u + d  # noqa: E731
    return MonotoneMap.from_intervals(f, 1, 1, intervals, [1])


def _scalar_answers(n_cells, intervals=(([0.0], [0.2]),), n_u=5):
    grid = RectangularPartition.uniform([-2.0], [1.0], [n_cells])
    U = np.linspace(-1.0, 1.0, n_u)[:, None]
    pair = SparsePair(_scalar(intervals), grid, U, input_box=([-1.0], [1.0]))
    return grid, pair, pair.cell_answers([-np.inf], [1.0])


@pytest.mark.parametrize("n_cells", [6, 30, 300])
def test_scalar_answers_are_sound_and_close(n_cells):
    grid, pair, ca = _scalar_answers(n_cells)
    x_star = 0.8
    lo, hi = grid.cell_boxes(np.arange(grid.n_cells))
    yes, no = ca == core.YES, ca == core.NO
    assert np.all(hi[yes, 0] <= x_star + 1e-12)  # every state of a yes cell is safe
    assert np.all(lo[no, 0] >= x_star - 1e-12)  # every state of a no cell is unsafe
    # Thm. 3 style gap: the undecided band is a few cells around x*
    und = ~(yes | no)
    assert und.sum() <= 3
    assert np.all((lo[und, 0] <= x_star + 3.0 / n_cells) & (hi[und, 0] >= x_star - 3.0 / n_cells))


def test_union_of_disturbance_intervals_uses_each_top():
    # D = [0, 0.1] u [0.15, 0.2]: the worst disturbance is 0.2 again, so the answers match
    _, _, one = _scalar_answers(30)
    _, pair, two = _scalar_answers(30, (([0.0], [0.1]), ([0.15], [0.2])))
    assert pair.model.worst.tolist() == [[0.1], [0.2]]
    assert np.array_equal(one, two)


def test_answers_are_records_and_agree_with_cells():
    grid, pair, ca = _scalar_answers(30)
    a, ru, rl = pair.answers([-np.inf], [1.0])
    centres = grid.cell_centers(grid.all_indices())
    assert np.array_equal(a.at(centres), ca)
    # states beyond the grid (below it in the order) are answered too: yes from the
    # upper abstraction's open cell, never no (the lower abstraction's extra cell wins)
    assert a.at([[-50.0]])[0] == core.YES
    no = [p for p in a.pieces if p.value == core.NO]
    assert len(no) == 1 and isinstance(no[0].guarantee.claim, core.NoController)
    assert "lower-closed safe set" in no[0].guarantee.claim.conditions
    assert pair.lower().relation.left == "concrete" and pair.upper().relation.left == "abstract"


def test_family_gives_the_same_answers():
    grid, pair, ca = _scalar_answers(30)
    fam = pair.family()
    up, lo = pair.upper(), pair.lower()
    masks = {
        "upper-sparse": up.safe_mask([-np.inf], [1.0]),
        "lower-sparse": lo.safe_mask([-np.inf], [1.0]),
    }
    assert fam.members[0].gives == {"yes"} and fam.members[1].gives == {"no"}
    a, _ = fam.answers("safety", lambda m: {"safe": masks[m.name]})
    assert np.array_equal(a.at(grid.cell_centers(grid.all_indices())), ca)


def test_inputs_must_contain_the_smallest_input():
    grid = RectangularPartition.uniform([-2.0], [1.0], [10])
    with pytest.raises(ValueError, match="smallest input"):
        SparsePair(_scalar([([0.0], [0.2])]), grid, [[0.0], [1.0]], input_box=([-1.0], [1.0]))


def test_partitions_and_witness():
    grid = RectangularPartition.uniform([0.0, 0.0], [70.0, 15.0], [7, 3])
    sig = [-1.0, 1.0]
    up, lo = OpenBelowGrid(grid, sig), GridAndBelow(grid, sig)
    far = np.array([[200.0, 7.0]])  # h above the grid: below it in the order
    assert up.covers(far)[0] and lo.covers(far)[0]
    assert lo.index_of(far)[0] == lo.sink
    assert up.index_of(far)[0] == up.index_of([[69.0, 7.0]])[0]
    with pytest.raises(ValueError):
        up.index_of([[-1.0, 7.0]])  # h < 0: outside X
    w = core.CornerOrder(up, "upper", sig)
    q = int(up.index_of([[30.0, 7.0]])[0])
    assert w.contains([30.0, 7.0], q) and w.contains([65.0, 0.0], q)
    assert not w.contains([5.0, 7.0], q)
    wl = core.CornerOrder(lo, "lower", sig)
    assert wl.contains([10.0, 14.0], q) and not wl.contains([65.0, 14.0], q)
    assert wl.contains([200.0, 0.0], lo.sink)
    m = core.OrderedOutputs(sig, "concrete")
    assert m.matches([40.0, 1.0], [30.0, 2.0]) and not m.matches([20.0, 1.0], [30.0, 2.0])


def test_input_box_and_safe_box_are_checked():
    grid = RectangularPartition.uniform([-2.0], [1.0], [10])
    m = _scalar([([0.0], [0.2])])
    with pytest.raises(ValueError, match="lie in the input box"):
        SparsePair(m, grid, [[-1.0], [2.0]], input_box=([-1.0], [1.0]))
    pair = SparsePair(m, grid, [[-1.0], [1.0]], input_box=([-1.0], [1.0]))
    with pytest.raises(ValueError, match="lower closed"):
        pair.upper().safe_mask([-1.5], [1.0])  # bounded below: not lower closed


def test_no_pieces_claim_every_controller():
    _, pair, _ = _scalar_answers(30)
    a, _, _ = pair.answers([-np.inf], [1.0])
    no = [p for p in a.pieces if p.value == core.NO][0]
    assert "R-0077" in no.guarantee.results
    assert "every controller" in no.guarantee.claim.conditions


def _scalar_system(U=(-1.0, 1.0)):
    return core.DiscreteTimeSystem(
        lambda x, u, w: 2.0 * x + u + w,
        core.Box([-np.inf], [1.0]),
        core.Box([U[0]], [U[1]]),
        disturbance=core.Uncertainty(core.Box([0.0], [0.2])),
    )


def test_records_check_the_side_conditions_of_def_3():
    _, pair, _ = _scalar_answers(10)
    sys = _scalar_system()
    up, lo = pair.upper().as_abstraction(sys), pair.lower().as_abstraction(sys)
    assert up.relation.left == "abstract" and lo.relation.left == "concrete"
    # outputs: the cell's corner in the relation (upper / lower; the extra cell is open below)
    assert up.abstract.output_map(0)[0] == pytest.approx(-1.7)
    assert up.abstract.output_map(9)[0] == 1.0
    assert lo.abstract.output_map(0)[0] == -2.0 and lo.abstract.output_map(10)[0] == -np.inf
    # the concrete state set must be the lower closure of the grid
    bad = core.DiscreteTimeSystem(sys.step, core.Box([-5.0], [1.0]), sys.input_space)
    with pytest.raises(ValueError, match="lower closure"):
        pair.upper().as_abstraction(bad)
    # (iii): upper inputs inside U; lower: some input below the least input of U
    with pytest.raises(core.RelationError, match="concrete input set"):
        pair.upper().as_abstraction(_scalar_system((-0.5, 1.0)))
    with pytest.raises(core.RelationError, match="least concrete input"):
        pair.lower().as_abstraction(_scalar_system((-2.0, 1.0)))
    with pytest.raises(core.RelationError, match="bounded box"):
        pair.upper().as_abstraction(_scalar_system((-np.inf, 1.0)))
    with pytest.raises(ValueError, match="signs"):
        core.OrderedInputPoints([[0.0]], signs=[1.0, 1.0])


def test_inflated_lower_abstraction_gives_no_answers():
    # x+ = x is safe everywhere, but the perturbed system loses every cell: no "no" may follow
    f = lambda x, u, d: x + 0.0 * u  # noqa: E731
    model = MonotoneMap.from_intervals(f, 1, 1, [([0.0], [0.0])], [1])
    grid = RectangularPartition.uniform([0.0], [10.0], [10])
    pair = SparsePair(model, grid, [[0.0]], input_box=([0.0], [0.0]), inflate=[1.5])
    assert not pair.lower().safety([-np.inf], [10.0]).winning[:10].any()
    with pytest.raises(ValueError, match="perturbed"):
        pair.answers([-np.inf], [10.0])
    with pytest.raises(ValueError, match="perturbed"):
        pair.lower().member()
    sys = core.DiscreteTimeSystem(
        lambda x, u, w: x + 0.0 * u, core.Box([-np.inf], [10.0]), core.Box([0.0], [0.0])
    )
    with pytest.raises(ValueError, match="perturbed"):
        pair.lower().as_abstraction(sys)


def test_answer_finite_still_refuses_other_witnesses():
    grid, pair, _ = _scalar_answers(10)
    lo = pair.lower()
    # the corner order answers per cell only for the kind whose transfer is existential
    up = pair.upper()
    fr = core.Relation("feedback_refinement", "concrete", witness=up.relation.witness,
                       interface=up.relation.interface)  # fmt: skip
    with pytest.raises(ValueError, match="upper alternating"):
        core.answer_finite(up.transitions, up.partition, "safety", relation=fr,
                           guarantee=core.Guarantee(core.RelationHolds(fr)),
                           safe=up.safe_mask([-np.inf], [1.0]))  # fmt: skip
    rel = core.Relation("upper_alternating_simulation", "concrete", witness=core.Identity())
    g = core.Guarantee(core.RelationHolds(rel))
    with pytest.raises(ValueError, match="cell membership"):
        core.answer_finite(lo.transitions, lo.partition, "safety", relation=rel, guarantee=g,
                           safe=lo.safe_mask([-np.inf], [1.0]))  # fmt: skip


# ---------------------------------------------------------------- vehicle, Sec. VI


@pytest.fixture(scope="module")
def vehicle():
    from ddma.benchmarks import vehicle_saoud as vs

    sysd = vs.discretize_2d(vs.benchmark_2d().system)
    model = MonotoneMap.from_intervals(
        lambda x, u, d: sysd.step(x, u, d), 2, 1, [([vs.D_LO], [vs.D_HI])], [-1],
        state_signs=[-1, 1], input_signs=[1],
    )  # fmt: skip
    U = np.linspace(vs.U_MIN, vs.U_MAX, 10)[:, None]

    def exact(X, steps=40):
        x = np.array(X, float)
        ok = np.ones(len(x), bool)
        u = np.full((len(x), 1), vs.U_MIN)
        d = np.full((len(x), 1), vs.D_LO)
        for _ in range(steps):
            ok &= x[:, 0] >= 0
            x = sysd.step(x, u, d)
        return ok

    return vs, model, U, exact


def test_vehicle_fig4_counts_and_soundness(vehicle):
    vs, model, U, exact = vehicle
    grid = RectangularPartition.uniform([0.0, 0.0], [vs.H_MAX, vs.V_MAX], [20, 14])
    pair = SparsePair(model, grid, U, input_box=([vs.U_MIN], [vs.U_MAX]))
    ca = pair.cell_answers([0.0, -np.inf], [np.inf, vs.V_MAX])
    assert {k: int((ca == k).sum()) for k in (1, 0, -1)} == {1: 229, 0: 49, -1: 2}
    P = np.random.default_rng(0).uniform([0, 0], [vs.H_MAX, vs.V_MAX], (20000, 2))
    q, ex = grid.index_of(P), exact(P)
    assert not np.any((ca[q] == core.YES) & ~ex)  # Thm. 2: yes states are safe
    assert not np.any((ca[q] == core.NO) & ex)  # Thm. 2: no states are unsafe


def test_vehicle_theorem3_gap(vehicle):
    """Thm. 3 with Thm. 1: L_{Sigma_eps} <=_u^eta U_Sigma for eps from eq. (13) with the
    paper's alpha (Sec. VI-B), so every cell L_{Sigma_eps} wins for S, U_Sigma wins for S
    widened by eta. A check of this instance: ddma's lower abstraction has a winning extra
    state for h > 70 (Assumption 3 does not hold as such), harmless here because every
    h > 70 is truly winning."""
    vs, model, U, _ = vehicle
    grid = RectangularPartition.uniform([0.0, 0.0], [vs.H_MAX, vs.V_MAX], [20, 14])
    eps = precision_from_cells([[1, 1], [0, 1]], [vs.H_MAX / 20, vs.V_MAX / 14])
    S = ([0.0, -np.inf], [np.inf, vs.V_MAX])
    eta = [vs.H_MAX / 20, vs.V_MAX / 14]
    wide = ([-eta[0], -np.inf], [np.inf, vs.V_MAX + eta[1]])
    ub = ([vs.U_MIN], [vs.U_MAX])
    up = SparsePair(model, grid, U, ub).upper().safety(*wide).winning
    le = SparsePair(model, grid, U, ub, inflate=eps).lower().safety(*S).winning[: grid.n_cells]
    assert le.sum() > 0 and not np.any(le & ~up)
