"""Sets that are never left, read from certificates, relations and safe cells (R-0295, item 11)."""

import numpy as np
import pytest

from ddma.core import (
    Abstraction,
    AffineFeedback,
    Box,
    CertificateNotProven,
    Citation,
    Decrease,
    Equal,
    ExplicitTransitions,
    FiniteTransitionSystem,
    Guarantee,
    IndexSet,
    LinearSystem,
    MaxAffine,
    Method,
    Relation,
    RelationHolds,
    SomeInput,
    SystemPair,
    barrier_decrease,
    check_certificate,
    invariant_set,
)
from ddma.core.system.systems import with_output

ABS = MaxAffine.distance([0.0])


def plant(a=0.5, u=9.0, x=10.0):
    return LinearSystem(
        a, 1.0, Box([-x], [x]), Box([-u], [u]), E=1.0, disturbance=Box([-1], [1])
    )  # fmt: skip


def test_a_level_set_of_one_system():
    c = check_certificate(plant(2.0, 5.0), ABS, barrier_decrease(4.0), SomeInput())
    S = invariant_set(c)
    assert S.of == "states" and S.order == (("some", "input"), ("every", "successor"))
    assert S.contains([4.0]) and not S.contains([4.1])
    assert S.value([4.0]) == 0 and S.value([4.1]) == 1
    assert S.guarantee.claim.kind == "specification_satisfied"
    with pytest.raises(TypeError):
        S.contains([1.0], [1.0])
    with pytest.raises(CertificateNotProven):
        invariant_set(c, level=5.0)
    small = LinearSystem(0.5, 1.0, Box([-10], [10]), Box([-1], [1]))
    free = invariant_set(check_certificate(small, ABS, Decrease(0.5, 1, level=4)))
    assert free.order[0] == ("every", "input")
    assert S.to_dict()["members"] == {"type": "level_set", "level": 4.0}


def test_a_level_set_of_two_systems_keeps_the_order_of_choices():
    model = LinearSystem(0.5, 1.0, Box([-9], [9]), Box([-4], [4]))
    big = plant(x=100.0)
    c = check_certificate(
        SystemPair(big, model), MaxAffine.gap(1.0, 1.0), Decrease(0.5, 1, level=2)
    )
    S = invariant_set(c)
    assert S.of == "pairs" and S.contains([3.0], [1.0]) and not S.contains([3.1], [1.0])
    assert [q for q, _ in S.order] == ["every", "some", "every", "every"]
    assert S.order[0][1] == "abstract input"
    assert S.in_words().startswith("for every abstract input, some concrete input")
    R = invariant_set(c.as_abstraction())  # the same set, read as a relation
    assert R.contains([3.0], [1.0]) and not R.contains([3.1], [1.0])
    assert R.order[-1] == ("some", "abstract successor")
    assert R.guarantee.claim.kind == "relation_holds"


class _Cells:
    """Cell floor(x) + 2 of [-2, 2)."""

    name = "unit_cells"

    def abstract_state(self, x):
        x = np.asarray(x, float)
        q = np.clip(np.floor(x[..., 0]).astype(int) + 2, 0, 3)
        return int(q) if x.ndim == 1 else q

    __call__ = abstract_state

    def contains(self, x_c, x_a):
        return bool(np.all(self.abstract_state(np.asarray(x_c, float)) == np.asarray(x_a)))


def grid(kind="alternating_simulation", left="abstract"):
    """x+ = x + u with u in {-1, 1} on four unit cells: 0 1 2 3 (moves outside are not enabled)."""
    enabled, rows = np.zeros((4, 2), bool), []
    ptr = [0]
    for q in range(4):
        for p, u in enumerate((-1, 1)):
            if 0 <= q + u <= 3:
                enabled[q, p] = True
                rows.append(q + u)
            ptr.append(len(rows))
    cells, Q = _Cells(), IndexSet(4)
    s = LinearSystem(1.0, 1.0, Box([-2], [2]), Box([-1], [1]))
    A = FiniteTransitionSystem(ExplicitTransitions(enabled, ptr, rows), output_space=Q)
    r = Relation(kind, left=left, output_match=Equal(), witness=cells,
                 interface=lambda x, q, p: np.array([[-1.0], [1.0]][int(p)]))  # fmt: skip
    g = Guarantee(RelationHolds(r), sources=(Citation("tabuada2009verification", "Def. 4.19"),))
    return Abstraction(with_output(s, Q, cells), A, r, (g,), Method("test"))


def test_safe_cells_of_a_grid():
    a = grid()
    S = invariant_set(a, cells=[False, True, True, False])  # -1 <= x < 1: left, right, left, ...
    assert S.of == "states" and S.order[0] == ("some", "input")
    assert S.contains([0.5]) and S.contains([-1.0]) and not S.contains([1.5])
    assert S.guarantee.depends_on == (a.guarantee,)
    assert S.members.to_dict()["cells"] == [1, 2]
    with pytest.raises(ValueError, match="from cell 1 every input"):
        invariant_set(a, cells=[False, True, False, False])
    with pytest.raises(ValueError, match="no cell"):
        invariant_set(a, cells=[False] * 4)
    with pytest.raises(ValueError, match="one flag per state"):
        invariant_set(a, cells=[True])


def test_without_a_choice_of_inputs_every_input_must_stay():
    a = grid("simulation", "concrete")
    with pytest.raises(ValueError, match="some input"):  # x = 1.5, u = 1 leaves [-2, 2]
        invariant_set(a, cells=[True] * 4)
    small = LinearSystem(0.5, 1.0, Box([-10], [10]), Box([-1], [1]))
    two = check_certificate(small, ABS, Decrease(0.5, 1, level=4)).as_abstraction()
    assert invariant_set(two, cells=[True, False]).order[0] == ("every", "input")
    with pytest.raises(ValueError, match="some input"):
        invariant_set(a, cells=[False, True, True, False])
    assert invariant_set(a).order[0] == ("every", "concrete input")


def test_the_two_cells_of_a_certificate_are_a_safe_cell_set():
    c = check_certificate(plant(), ABS, barrier_decrease(4.0), AffineFeedback([[0.0]]))
    S = invariant_set(c.as_abstraction(), cells=[True, False])
    assert S.contains([4.0]) and not S.contains([4.5])


def test_what_is_not_read_as_a_set_that_is_never_left():
    with pytest.raises(TypeError, match="no set"):
        invariant_set(3)
    with pytest.raises(TypeError, match="direction"):
        invariant_set(grid("simulation", "abstract"), cells=[True] * 4)
