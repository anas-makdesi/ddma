"""An end date for old results: room left divided by the speed of the change (R-0358)."""

import importlib.util
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from ddma import RectangularPartition, SymbolicAbstraction, safety
from ddma.core import (
    ChangeLimit,
    Guarantee,
    ModelContainment,
    SpecificationSatisfied,
    TimeScope,
    TransitionData,
    ValidDates,
    after_update,
    data_basis,
    update_controller,
    update_safety,
    with_data,
    with_end_date,
)
from ddma.methods.robustness_margins import (
    ReachBoxes,
    end_date,
    layered_controller,
    robustness_margins,
)

INPUTS = np.array([-5.0, -2.0, 2.0, 5.0])


def layout(goal="safety", target=(True,) * 6, cells=6):
    """x+ = 2x + u + w, |w| <= 0.9, cells of length 2 on [-6, 6]."""
    X = RectangularPartition([np.linspace(-6, 6, cells + 1)])

    def image(lo, hi, u):
        return 2 * lo + u - 0.9, 2 * hi + u + 0.9

    reach = ReachBoxes.from_box_image(image, X, INPUTS[:, None])
    return layered_controller(reach, goal, np.array(target))


def example():
    path = Path(__file__).resolve().parents[1] / "examples" / "changing_system.py"
    spec = importlib.util.spec_from_file_location("changing_system", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def claim(**kw):
    return Guarantee(SpecificationSatisfied("safety"), status="new_unproven", **kw)


# ---------------------------------------------------------------------- by hand
def test_layout_example_ten_steps():
    e = end_date(layout(), 0.01, since=0)
    assert e.room == pytest.approx([0.1])  # 2 * 4 - 5 + 0.9 = 3.9, up to 4
    assert e.dates.first == 0 and 9 < e.dates.last < 10 and e.dates.steps() == 10
    g = e.guarantee
    assert g.claim.proves("safety") and g.status == "new_unproven"
    assert {"R-0148", "R-0358"} <= set(g.results)
    assert {c.key for c in g.sources} == {"aitsi2026specification", "malik2026cips"}
    assert "change_limit_everywhere" in [a.name for a in g.assumptions]


@pytest.mark.parametrize("sign", [1, -1])
def test_layout_example_really_holds_until_then(sign):
    """Worst disturbance and worst shift: safe for ten steps from every start, and with a shift
    of 0.11 the state 4 is left."""
    c = layout()
    p = c.allowed.argmax(axis=1)
    x = np.linspace(-4, 4, 4001)
    for k in range(10):
        q = np.clip(((x + 6) // 2).astype(int), 1, 4)
        x = 2 * x + INPUTS[p[q]] + sign * (0.9 + 0.01 * k)
        assert np.abs(x).max() <= 4 + 1e-9
    assert 2 * 4 - 5 + 0.9 + 0.11 > 4


def test_same_end_as_a_model_for_a_long_period():
    """The heater of the guide: the model for minute 0 alone, extended by its room (0.3), ends
    where a model for the whole period ends (10:30)."""
    ex = example()
    c = ex.warm_room([(0, 1.0)], 0, 0)
    assert c.guarantee.valid_dates() == ValidDates(0, 0)
    e = end_date(c, 0.01, inputs="best")
    assert e.room == pytest.approx([0.3])
    assert ex.last_safe_minute([(0, 1.0)], 0) == 30 == pytest.approx(e.dates.last)
    assert e.dates.last < 30 and e.controller.domain.all()
    assert np.all(e.controller.allowed <= c.allowed) and e.controller.allowed.any(axis=1).all()
    # the chain below still says "minute 0"; the new step speaks for it
    assert e.guarantee.depends_on[0].valid_dates() == ValidDates(0, 0)
    assert end_date(c, 0.01).dates.last <= e.dates.last
    with pytest.raises(ValueError, match="already names"):
        end_date(c, 0.01, since=0)


# ---------------------------------------------------------------------- limit 0, refusals
def test_limit_zero_changes_nothing():
    c = example().warm_room([(0, 1.0)], 0, 0, limit=0.0)
    for zero in (None, 0.0, ChangeLimit(0.0, jumps=[(3, 0.0)])):
        e = end_date(c, zero)
        assert e.dates is None and e.controller is c and "R-0358" not in e.guarantee.results
        g = claim()
        assert with_end_date(g, 0.1, zero) is g


def test_refusals():
    with pytest.raises(ValueError, match="since is needed"):
        end_date(layout(), 0.01)
    with pytest.raises(ValueError, match="no meaning"):
        end_date(layout("persistence"), 0.01, since=0)
    with pytest.raises(ValueError, match="works nowhere"):
        end_date(layout(target=np.zeros(6, bool)), 0.01, since=0)
    with pytest.raises(ValueError, match="inputs"):
        end_date(layout(), 0.01, since=0, inputs="some")
    with pytest.raises(ValueError, match="only results"):
        with_end_date(Guarantee(ModelContainment(), status="new_unproven"), 0.1, 0.01, since=0)
    with pytest.raises(ValueError, match="finite date"):
        with_end_date(claim(), 0.1, 0.01, since=np.inf)
    with pytest.raises(ValueError, match="no date"):
        with_end_date(claim(dates=ValidDates(3, 1)), 0.1, 0.01)
    with pytest.raises(ValueError, match="own_dates"):
        claim(own_dates=True)


# ---------------------------------------------------------------------- the last date
def test_last_date():
    assert 9.99 < ChangeLimit(0.01).last_date(0, 0.1) < 10
    assert ChangeLimit(0.01).last_date(5, 0) == 5
    assert ChangeLimit([0.01, 0]).last_date(0, [np.inf, 0]) == np.inf
    jump = ChangeLimit(0.01, jumps=[(4, 0.05), (20, 1)])
    assert jump.last_date(0, 0.1) == pytest.approx(5)  # 0.05 at 4, 0.01 per unit of time
    assert jump.last_date(4, 0.1) == pytest.approx(14)  # the jump at 4 is over
    assert 3.99 < jump.last_date(0, 0.09) < 4  # the jump at 4 uses up all that is left
    assert 19.99 < ChangeLimit(0, jumps=[(20, 1)]).last_date(0, 0.5) < 20
    with pytest.raises(ValueError):
        jump.last_date(0, -1)


def test_last_date_against_the_limit_itself():
    rng = np.random.default_rng(0)
    for since in (0.0, -3.0, 1.7e9):
        for _ in range(100):
            m = int(rng.integers(1, 4))
            limit = ChangeLimit(
                rng.uniform(0, 1, m) * rng.integers(0, 2, m),
                jumps=[(since + rng.uniform(-1, 5), rng.uniform(0, 1, m)) for _ in range(3)],
            )
            room = rng.uniform(0, 3, m)
            last = limit.last_date(since, room)
            if last == np.inf:
                assert np.all(limit.between(since, since + 1e6, m)[0] <= room)
                continue
            now = limit.between(since, last, m)[0]
            assert np.all((now < room) | (now == 0))
            later = limit.between(since, last + 1e-5, m)[0]
            assert np.any((later >= room - 1e-5) & (later > 0))


def test_a_change_equal_to_the_room_is_not_covered():
    """In decimal numbers the change equals the room at the date named here, but in floating point
    it can come out smaller: 3 * 0.3 < 0.9 and 0.7 + 0.1 < 0.8. The end lies before it."""
    assert 3 * 0.3 < 0.9 and 0.7 + 0.1 < 0.8
    assert 2.999999 < ChangeLimit(0.3).last_date(0, 0.9) < 3
    assert 1.999999 < ChangeLimit(0, jumps=[(1, 0.7), (2, 0.1)]).last_date(0, 0.8) < 2
    rng = np.random.default_rng(0)
    for _ in range(500):
        rate, k, start = (int(v) for v in rng.integers([1, 1, -500], [1000, 200, 20000]))
        every = int(rng.choice([1, 10, 100]))  # hundredths
        # the change after k steps is rate / 1000 * k * every / 100: exactly the room
        room = float(Fraction(rate * k * every, 100_000))
        first, step = start / 100, every / 100
        last = ChangeLimit(rate / 1000).last_date(first, room)
        assert ValidDates(first, last).steps(every=step) == k
        assert Fraction(last) < Fraction(start + k * every, 100)
        jumps = [(first + (j + 1) * step, rate / 1000) for j in range(k)]
        assert (
            ChangeLimit(0, jumps).last_date(first, float(Fraction(rate * k, 1000))) < jumps[-1][0]
        )


def test_a_step_that_starts_at_the_jump_is_not_covered():
    """The jump at 0.9 uses up the room. Steps of 0.3 start at 0, 0.3, 0.6 and 0.9; in floating
    point the last one starts a little before 0.9 and must not count."""
    last = ChangeLimit(0, [(0.9, 1)]).last_date(0, 1)
    assert 3 * 0.3 < 0.9 and ValidDates(0, last).steps(every=0.3) == 3
    rng = np.random.default_rng(1)
    for start in (0, 170_000_000_012):  # hundredths; the second is a date in seconds since 1970
        for _ in range(500):
            k, every = int(rng.integers(1, 200)), int(rng.integers(1, 500))
            moment = float(Fraction(start + k * every, 100))
            last = ChangeLimit(0, [(moment, 1)]).last_date(start / 100, 1)
            assert ValidDates(start / 100, last).steps(every=every / 100) == k


def test_many_jumps_added_up():
    """The exact sum of the jumps is the room; adding them up one by one loses a little."""
    for n, size, first in ((9711, 394, 51_310_000), (36_620, 22_100, 0)):  # in 1 / 100,000
        jumps = [(0.5, first / 1e5)] + [(j + 1.0, size / 1e5) for j in range(n)]
        room = float(Fraction(first + n * size, 100_000))
        assert n - 1 < ChangeLimit(0, jumps).last_date(0, room) < n


def test_verdict_when_the_change_equals_the_room():
    """Room 0.9, at most 0.3 more per step: proven for the steps 0, 1, 2, not for step 3."""
    g = with_end_date(claim(), 0.9, 0.3, since=0)
    assert g.valid_dates().steps() == 3
    assert list(g.valid_dates().contains([0, 1, 2, 3])) == [True, True, True, False]


def test_steps_of_a_period():
    assert ValidDates(0, 9.99).steps() == 10 and ValidDates(0, 9.99).steps(9.5) == 1
    assert ValidDates(0, 9.99).steps(10) == 0 and ValidDates(0, np.inf).steps(3) == np.inf
    assert ValidDates(0, 0.3).steps(every=0.1) == 3 + (3 * 0.1 <= 0.3)
    with pytest.raises(ValueError):
        ValidDates(0, 1).steps(every=0)


# ---------------------------------------------------------------------- the abstraction later on
def test_controller_wins_on_the_changed_system():
    """Random planar systems that drift: at the last date the controller still keeps its domain
    on the grid model of the changed system, in the worst direction; with speeds per output."""
    rng = np.random.default_rng(1)
    X = RectangularPartition.uniform([-1, -1], [1, 1], [12, 12])
    tested = 0
    for _ in range(12):
        A, rate = rng.uniform(-0.6, 0.6, (2, 2)), np.array([0.01, rng.uniform(0, 0.05)])
        mid = np.abs(A) @ np.full(2, 1 / 12)

        def image(lo, hi, u, push=0.0, A=A, mid=mid):
            c = (lo + hi) / 2 @ A.T + 0.5 * u
            return c - mid - push, c + mid + push

        U = [[a, b] for a in (-1, 0, 1) for b in (-1, 0, 1)]
        scale = np.maximum(rate / rate.max(), 1e-3)
        R = ReachBoxes.from_box_image(image, X, U, scale=scale)
        c = layered_controller(R, "safety", rng.uniform(size=144) < 0.97)
        if not c.domain.any():
            continue
        e = end_date(c, ChangeLimit(rate), since=2, inputs="best")
        # a cell nearer than 1e-9 of its width counts as met: stay that much below the end
        push = (1 - 1e-6) * ChangeLimit(rate).between(2, e.dates.last, 2)[0]
        later = ReachBoxes.from_box_image(lambda *a: image(*a, push=push), X, U)  # noqa: B023
        d = np.flatnonzero(c.domain)
        ok = later.all_in_rows(d, c.domain)
        assert np.all(ok | ~e.controller.allowed[d]) and e.controller.allowed[d].any(axis=1).all()
        tested += e.dates.last > 2
    assert tested >= 5


def test_reaching_a_target():
    """Every step leads to the middle of the next cell of length 1, give or take 0.1: room 0.4."""
    X = RectangularPartition([np.arange(0.0, 6.0)])
    target = np.arange(5) == 0

    def image(lo, hi, u):  # contraction to the middle of the next cell
        mid = (lo + hi) / 2 + u
        return mid - 0.1, mid + 0.1

    c = layered_controller(ReachBoxes.from_box_image(image, X, [[-1.0]]), "reachability", target)
    e = end_date(c, 0.1, since=0)
    assert e.room == pytest.approx([0.4]) and e.dates.steps() == 4
    assert e.guarantee.claim.proves("reachability")


# ---------------------------------------------------------------------- after an update
def _data(*rows):
    x, y, t = np.array(rows, float).T
    return TransitionData(x[:, None], np.ones((len(x), 1)), y[:, None], times=t)


def test_verdict_no_longer_ignores_the_dates():
    """The example of the design: a second measurement 1200 s later, on a changed system."""
    old = _data((20, 21, 0))
    both = old.extend(_data((20.5, 21.4, 1200)))
    g = with_data(claim(), data_basis(old, "tightens"))
    assert after_update(g, both).state == "holds"  # a fixed system
    assert after_update(g, both, change=0) == after_update(g, both)
    for data in (old, both):
        v = after_update(g, data, change=0.01)
        assert v.state == "to_recompute" and "fixed one" in v.reasons[-1]
    dated = with_end_date(g, 0.1, 0.0001, since=0)  # until second 1000
    v = after_update(dated, both, change=0.0001)
    assert v.state == "to_recompute" and "now it is 1200" in v.reasons[-1]
    assert v.valid_dates == dated.valid_dates() and "valid_dates" in v.to_dict()
    v = after_update(dated, old.extend(_data((20.5, 21.4, 900))))
    assert v.state == "holds" and v.added == 1 and v.valid_dates.last < 1000
    assert after_update(dated, old).state == "unchanged"
    assert not after_update(dated, old, now=1001).keeps
    with pytest.raises(ValueError, match="now"):
        after_update(dated, old, now=np.nan)
    undated = with_data(claim(dates=ValidDates(0, 5)), data_basis(old, "tightens"))
    v = after_update(undated, TransitionData([[20.0]], [[1.0]], [[21.0]]))
    assert not v.keeps and "pass now" in v.reasons[-1]


def test_update_step_with_an_end_date():
    ex = example()
    safe = np.ones(ex.ROOM.n_cells, bool)

    def setup():
        a = SymbolicAbstraction(ex.ROOM, ex.POSITIONS, ex.heater_model([(0, 1.0)], 0, 0))
        c = safety(a, safe)
        return a, c, end_date(c, 0.01, inputs="best").guarantee

    old = TransitionData([[20.0]], [[0.0]], [[21.0]], times=[0])
    for minute, keeps in ((20, True), (31, False)):
        a, c, g = setup()
        new = TransitionData([[20.0]], [[0.0]], [[20.9]], times=[minute])
        r = update_safety(a, c, safe, old, new, guarantee=g)
        assert r.verdict.keeps == keeps and not r.kept and r.verdict.valid_dates == g.valid_dates()
        assert not update_safety(*setup()[:2], safe, old, new).verdict.keeps  # without its room


def test_update_step_refuses_a_model_that_forgets_the_dates():
    ex = example()
    a = SymbolicAbstraction(ex.ROOM, ex.POSITIONS, ex.heater_model([(0, 1.0)], 0, 0, limit=0.0))
    safe = np.ones(ex.ROOM.n_cells, bool)
    c = safety(a, safe)
    g = end_date(c, 0.01, since=0, inputs="best").guarantee
    old = TransitionData([[20.0]], [[0.0]], [[21.0]], times=[0])
    before = a.sim_map.f_bounds_at([[0, 0]])[0].copy()
    with pytest.raises(ValueError, match="for ever"):
        update_safety(a, c, safe, old, replace_date(old, 20), guarantee=g)
    np.testing.assert_array_equal(a.sim_map.f_bounds_at([[0, 0]])[0], before)


def replace_date(data, t):
    return TransitionData(data.states, data.inputs, data.successors, times=[t])


def test_update_step_speaks_about_the_old_controller():
    """The new controller allows inputs without room and holds for the dates of its model only."""
    ex = example()
    a = SymbolicAbstraction(ex.ROOM, ex.POSITIONS, ex.heater_model([(0, 1.0)], 0, 0))
    safe = np.ones(ex.ROOM.n_cells, bool)
    c = safety(a, safe)
    old = TransitionData([[20.0]], [[0.0]], [[21.0]], times=[0])
    kw = dict(guarantee=end_date(c, 0.01, inputs="best").guarantee)
    for update in (
        lambda new: update_safety(a, c, safe, old, new, **kw),
        lambda new: update_controller(a, c, old, new, lambda b: safety(b, safe), **kw),
    ):
        r = update(replace_date(old, 20))
        assert r.verdict.state == "holds" and not r.kept
        assert "old controller" in r.verdict.reasons[-1] and "until 0" in r.verdict.reasons[-1]
        assert r.controller.guarantee.valid_dates() == ValidDates(0, 0)


def test_a_faster_change_ends_the_result():
    old = _data((20, 21, 0))
    g = with_end_date(with_data(claim(), data_basis(old, "tightens")), 0.1, 0.01, since=0)
    assert after_update(g, old, change=0.01).state == "unchanged"
    v = after_update(g, old, change=0.02)
    assert not v.keeps and "smaller limit" in v.reasons[-1]
    with pytest.raises(ValueError, match="different numbers"):
        ChangeLimit([1, 1]).allows([1, 1, 1])
    a, b = ChangeLimit(1, jumps=[(3, 2)]), ChangeLimit([1, 0.5], jumps=[(3, 1), (3, 1)])
    assert a.allows(b) and a.allows(0) and a.allows(None) and not b.allows(a)
    assert not a.allows(ChangeLimit(1, jumps=[(4, 1)])) and not a.allows(ChangeLimit(1, [(3, 3)]))


def test_the_room_is_used_only_once():
    g = with_end_date(claim(), 0.1, 0.01, since=0)
    for twice in (g, claim(depends_on=(g,))):
        with pytest.raises(ValueError, match="already got"):
            with_end_date(twice, 0.1, 0.01)
    e = end_date(layout(), 0.01, since=0)  # the controller itself keeps its first dates
    assert end_date(e.controller, 0.01, since=0).dates == e.dates


def test_time_scope_is_kept():
    scope = TimeScope("sampling_instants", 0.5)
    g = with_end_date(claim(time_scope=scope), 0.1, 0.01, since=0)
    assert g.time_scope is scope
    with pytest.raises(ValueError, match="between"):
        with_end_date(claim(time_scope=TimeScope("all_times")), 0.1, 0.01, since=0)
    with pytest.raises(ValueError, match="between"):
        below = claim(time_scope=TimeScope("all_times"))
        with_end_date(claim(depends_on=(below,)), 0.1, 0.01, since=0)


# ---------------------------------------------------------------------- chains and boxes
def test_dates_of_a_chain_with_an_end_date():
    old = claim(dates=ValidDates(0, 5))
    longer = replace(claim(), depends_on=(old,), dates=ValidDates(0, 9), own_dates=True)
    assert longer.valid_dates() == ValidDates(0, 9) and longer.to_dict()["own_dates"]
    top = claim(depends_on=(longer,))
    assert top.valid_dates() == ValidDates(0, 9)
    # a second result on the old step still ends with it
    assert claim(depends_on=(longer, claim(depends_on=(old,)))).valid_dates() == ValidDates(0, 5)
    assert claim(depends_on=(longer, claim(dates=ValidDates(2, 7)))).valid_dates() == ValidDates(
        2, 7
    )


def test_an_open_end_is_not_printed_as_covered():
    g = with_end_date(claim(), 1.0, 0.1, since=0)
    assert g.valid_dates().last < 10 and "until 9.99999999" in g.describe()
    assert "until 10" not in g.describe()


def test_boxes_from_elsewhere_are_named():
    ex = example()
    c, other = (ex.warm_room([(0, 1.0)], 0, k) for k in (5, 3))
    own = end_date(c, 0.01, reach=ReachBoxes.from_abstraction(c.abstraction, boxes="model"))
    assert own.dates.first == 0 and own.dates.last >= 5 and not own.guarantee.conditional()
    e = end_date(c, 0.01, reach=ReachBoxes.from_abstraction(other.abstraction, boxes="model"))
    assert e.guarantee.conditional() and "reach_boxes" in [
        a.name for a in e.guarantee.all_assumptions()
    ]
    assert e.guarantee.depends_on[0].valid_dates() == ValidDates(0, 3)


def test_units_follow_the_jumps():
    """Two copies of the example, the first with a speed, the second with a jump at 4."""
    e = np.linspace(-6, 6, 7)
    X = RectangularPartition([e, e])
    U = np.array([[a, b] for a in INPUTS for b in INPUTS])

    def image(lo, hi, u):
        return 2 * lo + u - 0.9, 2 * hi + u + 0.9

    R = ReachBoxes.from_box_image(image, X, U)
    c = layered_controller(R, "safety", np.ones(36, bool))
    limit = ChangeLimit([0.01, 0], jumps=[(4, [0, 0.05])])
    end = end_date(c, limit, since=0).dates.last
    assert 9.9 < end < 10
    assert end_date(c, limit, since=0, reach=R).dates.last == pytest.approx(end)


def test_a_cell_without_an_input_is_refused():
    c = layout()
    c.allowed[2] = False
    with pytest.raises(ValueError, match="no input"):
        end_date(c, 0.01, since=0)


def test_boxes_of_the_model():
    ex = example()
    a = ex.warm_room([(0, 1.0)], 0, 0).abstraction
    near, exact = (ReachBoxes.from_abstraction(a, boxes=b) for b in ("cells", "model"))
    c = safety(a, np.ones(8, bool))
    m, more = robustness_margins(near, c).margin, robustness_margins(exact, c).margin
    assert np.all(m <= more + 1e-12) and more.max() > m.max() + 0.1
    lo, hi = a.X.cell_boxes(np.arange(8))
    # vent closed: 1 degree more, at most 0.7 less through the door
    np.testing.assert_allclose(exact._lo[:6, 0, 0], lo[:6] + 0.3)
    np.testing.assert_allclose(exact._hi[:6, 0, 0], hi[:6] + 1.0)
    with pytest.raises(ValueError, match="boxes"):
        ReachBoxes.from_abstraction(a, boxes="both")
