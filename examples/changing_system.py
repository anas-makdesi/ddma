"""A system that changes while it runs: every measurement has a date.

1. A heater that wears out. It warms a room by 1.0 degree per minute at 10:00 and loses at most
   0.01 per minute in every minute; an open door takes 0 to 0.7 degrees per minute. By hand: after
   30 minutes it still gives 1.0 - 30 * 0.01 = 0.7, so "the room stays at 19 degrees or more" is
   proven until 10:30. At 10:20 the heater gives 0.9: now it is proven until 10:40.
   The controller made for 10:00 alone has the room 1.0 - 0.7 = 0.3 left, and 0.3 / 0.01 = 30:
   without a new model or controller it is proven for the same 30 minutes.
2. A car that gets heavier, from 1200 to 1700 kg in ten minutes. Every 30 seconds it drives at
   72 km/h towards a wall 100 m away and brakes as late as its model allows. It learns from every
   stop. With measurements that count for ever it hits the wall; with dated ones it never does.

Run: ``python examples/changing_system.py``. The masses and forces are made up for the example.
"""

import numpy as np

from ddma import (
    AssumptionMonitor,
    BoundedDerivativeModel,
    FinitePointPartition,
    RectangularPartition,
    SymbolicAbstraction,
    safety,
)
from ddma.methods.robustness_margins import end_date

# ------------------------------------------------------------------ 1. the heater
DOOR = 0.7  # degrees per minute, at most
ROOM = RectangularPartition([np.linspace(19.0, 23.0, 9)])  # cells of half a degree
VENT = RectangularPartition([np.array([-1.0, 1.0, 3.0])])  # one cell per position of the vent
POSITIONS = FinitePointPartition([[0.0], [2.0]])  # the vent takes away 0 or 2 degrees per minute


def heater_model(measurements, first, last, limit=0.01):
    """Model of the room for the minutes ``first`` to ``last`` after 10:00, heater always on.

    ``measurements``: rows (minute, degrees gained in that minute) with door and vent closed.
    The vent is known (g). The door may be open later: ``g_bounds`` adds [-0.7, 0]."""
    t, gain = np.array(measurements, float).T
    x, zero = np.full((t.size, 1), 20.0), [[0.0]]  # the heater gives the same in every state
    return BoundedDerivativeModel.from_data(
        x, np.zeros((t.size, 1)), x + gain[:, None], RectangularPartition.product(ROOM, VENT),
        zero, zero, zero, zero, g=lambda X, U: X - U,
        g_bounds=lambda x_lo, x_hi, u_lo, u_hi: (x_lo - u_hi - DOOR, x_hi - u_lo),
        method="growth", times=t, change=limit, valid_dates=(first, last),
    )  # fmt: skip


def warm_room(measurements, first, last, limit=0.01):
    """Controller that keeps the room between 19 and 23 degrees."""
    model = heater_model(measurements, first, last, limit)
    room = SymbolicAbstraction(ROOM, POSITIONS, model)
    return safety(room, np.ones(ROOM.n_cells, bool))


def last_safe_minute(measurements, first, limit=0.01, horizon=60):
    """The last minute until which every state from 19 to 23 degrees is proven to be safe."""
    good = [
        k for k in range(first, horizon) if warm_room(measurements, first, k, limit).domain.all()
    ]
    return max(good) if good else None


# ------------------------------------------------------------------ 2. the car
TAU, FORCE, DRAG, W = 0.1, -6000.0, 0.02, 0.005  # s, N, 1/s, m/s
LIGHT, HEAVY = 1200.0, 1800.0  # kg, the outer limits
KG_PER_S = 1.0  # allowed change (true: 500 kg in 600 s)
LIMIT = TAU * abs(FORCE) * KG_PER_S / LIGHT**2  # the same as change of one step of the speed
SPEED = RectangularPartition([np.linspace(-0.5, 20.5, 43)])
NO_INPUT = np.zeros((1, 0))


def mass(t):
    """True mass at the time ``t`` (s)."""
    return 1200.0 + 500.0 * np.clip(t / 600.0, 0.0, 1.0)


def worst_braking(lesson, start, dated):
    """Per cell of the speed: the smallest braking of one step that is proven."""
    v, t, v_next = np.array(lesson).T
    model = BoundedDerivativeModel.from_data(
        v[:, None], np.zeros((v.size, 0)), v_next[:, None], SPEED,
        [[-TAU * DRAG]], [[0.0]], NO_INPUT, NO_INPUT, -W, W,
        g=lambda X, U: X, g_bounds=lambda a, b, c, d: (a, b), method="growth",
        times=t, change=LIMIT if dated else 0.0, valid_dates=(start, start + 20.0),
    )  # fmt: skip
    _, hi = model.f_bounds_at(np.arange(SPEED.n_cells)[:, None])
    return np.minimum(hi[:, 0], TAU * FORCE / HEAVY + W)  # never worse than the heaviest car


def stopping_distance(v, braking):
    """Largest distance until the car stands still, with the proven braking per cell."""
    d = 0.0
    while v > 0:
        d += v * TAU
        v += braking[int(SPEED.locate([[v]])[0, 0])]
    return d


def drive(dated, seed=0):
    """Twenty drives; returns the distance left at the wall (negative: it was hit)."""
    rng = np.random.default_rng(seed)

    def step(v, t):
        return v + TAU * (FORCE / mass(t) - DRAG * v) + rng.uniform(-W, W)

    lesson, v, t = [], 20.0, 0.0
    while v > 0:  # the first lesson, on an empty road
        lesson.append((v, t, step(v, t)))
        v, t = lesson[-1][2], t + TAU
    left = []
    for start in range(30, 601, 30):
        braking = worst_braking(lesson, float(start), dated)
        p, v, t, brake = 100.0, 20.0, float(start), False
        while v > 0:
            brake = brake or p - v * TAU < stopping_distance(v, braking)
            p, t0 = p - v * TAU, t
            if brake:
                lesson.append((v, t0, step(v, t0)))
                v = lesson[-1][2]
            t += TAU
        left.append(p)
    return np.array(left)


def main():
    """Print both examples."""
    first = [(0, 1.0)]
    both = first + [(20, 0.9)]
    print("1. Heater, the room stays between 19 and 23 degrees, minutes after 10:00")
    print(f"   measured 1.0 at minute 0: proven until {last_safe_minute(first, 0)}")
    print(f"   and 0.9 at minute 20:     proven until {last_safe_minute(both, 20)}")
    print(f"   {warm_room(both, 20, 40).guarantee.describe()}")
    old = end_date(warm_room(first, 0, 0), 0.01, inputs="best")
    print(
        f"   controller made for minute 0 only: room {old.room[0]:.3g}, "
        f"covers the next {old.dates.steps()} steps of a minute"
    )
    for later in (0.9, 0.7):
        watch = AssumptionMonitor([[0.0]], [[0.0]], change=0.01)
        watch.check([[20.0]], [[1.0]], times=0)
        alarm = watch.check([[20.0]], [[later]], times=20)
        print(f"   1.0 at minute 0, {later} at minute 20: {'ALARM' if alarm else 'no alarm'}")
    print("2. Car, distance left at the wall in 20 drives (m)")
    for dated in (False, True):
        left = drive(dated)
        name = "dated measurements" if dated else "measurements that count for ever"
        print(f"   {name}: smallest {left.min():.1f}, wall hit {int((left < 0).sum())} times")


if __name__ == "__main__":
    main()
