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

    from ..benchmarks.arch_linear import sample_exact

    register_sampler("consensus_network_zamani", sample_exact, scheme="exact")


_register_samplers()
