"""The guarantee of a controller on the grids of the builders for known systems."""

import numpy as np
import pytest

import ddma
from ddma.core import Box
from ddma.methods.symbolic import build_abstraction, build_box_abstraction

X = Box([-1.0, -1.0], [1.0, 1.0])
U = [[-1.0], [0.0], [1.0]]


def image(lo, hi, u):
    return 0.5 * lo + 0.1 * u, 0.5 * hi + 0.1 * u


def grids():
    box = ddma.AdaptiveBoxPartition(ddma.RectangularPartition.uniform(X.lo, X.hi, [4, 4]))
    return {
        "box image": build_box_abstraction(image, X, U, [8, 8]),
        "periodic": build_box_abstraction(image, X, U, [8, 8], periodic=(0,)),
        "free cells": build_box_abstraction(image, X, U, box),
        "growth bound": build_abstraction(
            lambda x, u, w: 0.5 * x + 0.1 * u, X, U, [8, 8], lambda r, u: 0.5 * r
        ),
    }


@pytest.mark.parametrize("name", list(grids()))
def test_safety_and_reach_avoid_can_say_what_they_prove(name):
    A = grids()[name]
    target = np.zeros(A.n_states, bool)
    target[A.n_states // 2] = True
    for ctrl, claim in (
        (ddma.safety(A, np.ones(A.n_states, bool)), "safety"),
        (ddma.reach_avoid(A, target), "reach_avoid"),
    ):
        g = ctrl.guarantee
        assert g.claim.specification == claim
        assert A.guarantee.assumptions[0] in g.all_assumptions()
        assert g.conditional  # the box image or growth bound is the caller's claim
        places = " ".join(c.location for c in g.sources)
        assert "Thm. VI.3" in places and "Thm. 3" not in places  # not the data-driven chain
        assert ("modulo the period" in g.note) == (name == "periodic")


def test_no_guarantee_without_a_relation():
    A = build_box_abstraction(image, X, U, [8, 8])

    def refuse():
        raise ValueError("no record")

    A.as_abstraction = refuse
    ctrl = ddma.safety(A, np.ones(A.n_states, bool), model_only=True)
    assert ctrl.guarantee is None
