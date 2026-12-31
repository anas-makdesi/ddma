"""Exact samplers of continuous-time benchmark entries, registered with the harness
(:func:`ddma.comparison.register_sampler`)."""

from __future__ import annotations

import numpy as np


def _register_samplers():
    from ..benchmarks import vehicle_saoud
    from ._core import register_sampler

    n = vehicle_saoud.SUBSTEPS

    def vehicle_2d(system, tau):
        return vehicle_saoud.discretize_2d(system, tau)

    def vehicle_3d(system, tau):
        return vehicle_saoud.discretize_3d(system, tau)

    vehicle_2d.__doc__ = (
        f"explicit Euler, {n} steps per period, v projected onto v >= 0 "
        "(vehicle_saoud.discretize_2d)"
    )
    vehicle_3d.__doc__ = (
        f"explicit Euler, {n} steps per period, velocities projected onto their bounds "
        "(vehicle_saoud.discretize_3d)"
    )

    register_sampler("vehicle_ct_saoud", vehicle_2d)
    register_sampler("vehicle3d_ct_saoud", vehicle_3d)

    def vehicle_maze_exact(system, tau):
        from ..benchmarks import vehicle_maze

        def step(x, u, w):
            x, u, w = np.atleast_2d(x), np.atleast_2d(u), np.atleast_2d(w)
            return vehicle_maze.flow(x, u, tau, w)

        return vehicle_saoud._sampled(system, step, tau)

    vehicle_maze_exact.__doc__ = (
        "exact solution, input and disturbance held constant (vehicle_maze.flow)"
    )
    for bid in (
        "vehicle_patrol_reissig",
        "vehicle_reach_ajeleye",
        "vehicle_reach_kazemi",
        "vehicle_reach_course",
    ):
        register_sampler(bid, vehicle_maze_exact, scheme="exact")

    def marine_vessel_exact(system, tau):
        from ..benchmarks import marine_vessel

        def step(x, u, w=None):
            return marine_vessel.flow(x, u, tau)

        return vehicle_saoud._sampled(system, step, tau)

    marine_vessel_exact.__doc__ = "exact solution, input held constant (marine_vessel.flow)"
    register_sampler("marine_vessel", marine_vessel_exact, scheme="exact")

    # the maze's outer walls: the vehicle must stay in the maze at all times, which the
    # reach-avoid specification leaves to the state set X (the sources draw X's boundary as
    # the maze's wall: Reissig et al. 2017, Fig. 6; Ajeleye et al. 2023, Fig. 2; Kazemi et
    # al. 2024, Figs. 3, 4). Read by the speed-margin check between sampling instants only
    # (agreed with Anas, 2026-12-14); the orientation is not bounded by a wall.
    from ..core.geometry.sets import Box
    from ._between import register_stay_in

    inf = np.inf
    for bid, (lo, hi) in {
        "vehicle_reach_ajeleye": ((0.0, 0.0), (10.0, 10.0)),
        "vehicle_reach_kazemi": ((0.0, 0.0), (10.0, 10.0)),
        "vehicle_reach_course": (vehicle_maze_course_xy()),
    }.items():
        register_stay_in(bid, Box([lo[0], lo[1], -inf], [hi[0], hi[1], inf]))

    from ..benchmarks.arch_linear import sample_exact

    register_sampler("consensus_network_zamani", sample_exact, scheme="exact")

    from ..benchmarks import dc_motor

    register_sampler("dc_motor_pola", dc_motor.sample_exact, scheme="exact")


def vehicle_maze_course_xy():
    """The position box of the small vehicle course (``vehicle_maze.COURSE_X``)."""
    from ..benchmarks.vehicle_maze import COURSE_X

    return COURSE_X[0][:2], COURSE_X[1][:2]


_register_samplers()
