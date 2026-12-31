"""A heated room whose sensor reports only when the temperature has changed by one degree.

Without heating the room cools towards 10 degrees outside; the heater adds up to 1 degree per
minute: x' = -0.05 (x - 10) + u, u = 0, 0.5 or 1. The controller sees the temperature only when
it has changed by 1 degree since the last reading, or after 10 minutes. So nobody knows how long
a step lasts. Goal: bring the room between 19.5 and 21 degrees, with a proven bound on the time,
and keep it between 14 and 24 at all times. For comparison: a reading every minute.

Run:  python examples/room_event_readings.py
"""

import numpy as np

import ddma
from ddma.core import (
    Box,
    ChangeTrigger,
    ContinuousTime,
    EventRule,
    LinearSystem,
    OracleTubes,
    event_system,
    step_durations,
)
from ddma.core.bound.oracles import build_oracle_abstraction
from ddma.methods.event_steps import build_event_abstraction
from ddma.methods.interval_reachability import MonotoneReachability

X = Box([14.0], [24.0])
heaters = [[0.0], [0.5], [1.0]]
room = LinearSystem(
    [[-0.05]], [[1.0]], c=[0.5], time=ContinuousTime(),
    state_space=X, input_space=Box([0.0], [1.0]), name="room",
)  # fmt: skip


def flow(x, u, t, w=None):
    """The exact temperature after ``t`` minutes."""
    e = np.exp(-0.05 * t)
    return e * x + (1 - e) * (10.0 + 20.0 * u)


def bounds(t):
    """Bounds on the temperature after ``t`` minutes: warmer now is warmer later."""

    def later(x, u=None, w=None):
        return flow(x, u, t)

    later.exact = True  # the closed form, not a numerical integration
    return MonotoneReachability(later, [0], continuous=True, tau=t)


def build(change, pieces=64):
    """The model of the room and the room itself, with a reading after each ``change``."""
    rule = EventRule(ChangeTrigger([change]), shortest=0.1, longest=10.0)
    system = event_system(room, rule, flow=flow)
    tubes = OracleTubes(bounds, room, rule.longest)
    model = build_event_abstraction(
        tubes, X, heaters, [100], rule, pieces=pieces, stay_in=X, system=system
    )
    return model, system


def fastest(model, system, start=16.03):
    """Proven bounds and one simulated run from ``start``: readings and minutes."""
    target = model.cells_inside([19.5], [21.0])
    readings = ddma.reach_avoid(model, target).value[model.cell_of([[start]])[0]]
    costs = ddma.cell_costs(model, target, step=step_durations(model)[1])
    plan = ddma.optimal_control(model, costs)
    x, minutes, n = np.array([[start]]), 0.0, 0
    bound = plan.cost_bound(x)[0]
    while not plan.stops_at(x[0]):
        u = model.U.points[[plan.policy[model.cell_of(x)[0]]]]
        x, lasted = system.dynamics.run(x, u)
        minutes, n = minutes + lasted[0], n + 1
    return int(readings), float(bound), n, float(minutes)


if __name__ == "__main__":
    print("start at 16.03 degrees, target 19.5 to 21")
    for change in (1.0, 0.5):
        model, system = build(change)
        readings, bound, n, minutes = fastest(model, system)
        print(
            f"a reading after a change of {change:g} degree: at most {readings} readings, "
            f"at most {bound:.1f} min (one run: {n} readings, {minutes:.1f} min)"
        )
    print(model.guarantee.time_scope.describe())
    every_minute = build_oracle_abstraction(bounds(1.0), X, heaters, [100])
    target = every_minute.cells_inside([19.5], [21.0])
    readings = ddma.reach_avoid(every_minute, target).value[every_minute.cell_of([[16.03]])[0]]
    print(f"a reading every minute: {int(readings)} readings")
