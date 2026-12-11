"""Write reference_grid_records.json: the record view of every MATLAB grid abstraction.

Run from the repository root:  python matlab/tests/make_reference_grid_records.py
run_grid_record_tests.m builds the same four grid abstractions (Reissig et al. 2017 growth
bound, Ajeleye et al. 2023, Coogan and Arcak 2015, thesis Ch. 3 Jacobian bounds) as the
other reference scripts, calls ddma.as_abstraction on each and compares the fields that
describe the record: systems (class, name, state and input sets), the feedback refinement
relation (kind, direction, witness, interface), the guarantee and the method (name, grid).
Python: GridAbstraction.as_abstraction (PRs 77, 80).
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

import make_reference_core as core_ref  # noqa: E402
import make_reference_growth_bound as gb_ref  # noqa: E402
import make_reference_jacobian_image as ji_ref  # noqa: E402
import make_reference_mixed_monotone as mm_ref  # noqa: E402
import make_reference_symbolic as sy_ref  # noqa: E402

from ddma import RectangularPartition  # noqa: E402
from ddma.core import Box  # noqa: E402
from ddma.methods.growth_bound import LipschitzBounds, build_growth_bound_abstraction  # noqa: E402
from ddma.methods.jacobian_image import (  # noqa: E402
    JacobianBoundImage,
    build_jacobian_bound_abstraction,
)
from ddma.methods.mixed_monotone import (  # noqa: E402
    build_mixed_monotone_abstraction,
    sign_stable_decomposition,
)
from ddma.methods.symbolic import (  # noqa: E402
    LipschitzGrowthBound,
    build_abstraction,
    lipschitz_matrix,
)


def space(s):
    out = {"type": s.to_dict()["type"]}
    d = s.to_dict()
    for k in ("lo", "hi", "points", "n"):
        if k in d:
            out[k] = d[k]
    return out


def system(s):
    return {
        "class": type(s).__name__,
        "name": s.name,
        "state_space": space(s.state_space),
        "input_space": space(s.input_space),
        "period": getattr(s.time, "period", None),
    }


def record(g):
    a = g.as_abstraction()
    r = a.relation
    p = a.method.parameters
    return {
        "concrete": system(a.concrete),
        "abstract": system(a.abstract),
        "relation": {
            "kind": r.kind,
            "left": r.left,
            "witness": r.witness.name,
            "interface": r.interface.name,
            "two_sided": bool(r.two_sided),
        },
        "guarantee": core_ref.guarantee(a.guarantees[0]),
        "method": {"name": a.method.name, "cells": p["cells"], "n_inputs": p["n_inputs"]},
        "n_transitions": int(g.n_transitions()),
    }


def symbolic():
    P, G = sy_ref.flow_matrices()
    beta = LipschitzGrowthBound(lipschitz_matrix(sy_ref.A, sy_ref.A), sy_ref.TAU, sy_ref.W_BAR)
    return build_abstraction(
        lambda x, u, w: x @ P.T + w @ G.T + u, Box([-2.0, -2.0], [2.0, 2.0]), sy_ref.INPUTS,
        [12, 10], beta,
    )  # fmt: skip


def growth_bound(bias):
    P, G, sim = gb_ref.system()
    X = RectangularPartition.uniform([-1, -1], [1, 1], [16, 16])
    inputs = np.array([[0.0, 0.0], [0.05, -0.05]])
    lip = LipschitzBounds(np.abs(P).sum(1).max(), np.abs(G).sum(1).max())
    return build_growth_bound_abstraction(
        sim, X, inputs, gb_ref.LAM, gb_ref.TAU, lip, k=3, bias=bias
    )


def mixed_monotone():
    S = sign_stable_decomposition(mm_ref.sys_F, mm_ref.SYS_SIGNS, np.eye(2), W=mm_ref.SYS_W)
    X = Box([0.0, 0.0], [2.0, 2.0])
    return build_mixed_monotone_abstraction(S, X, mm_ref.INPUTS, RectangularPartition(mm_ref.EDGES))


def jacobian_image():
    im = JacobianBoundImage(
        ji_ref.pend, ji_ref.A_LO, ji_ref.A_HI, w_lo=ji_ref.W_LO, w_hi=ji_ref.W_HI
    )
    X = Box([-1.0, -1.0], [1.0, 1.0])
    return build_jacobian_bound_abstraction(
        im, X, ji_ref.INPUTS, RectangularPartition(ji_ref.EDGES)
    )


def reference() -> dict:
    return {
        "symbolic": record(symbolic()),
        "growth_bound_corrected": record(growth_bound("corrected")),
        "growth_bound_paper": record(growth_bound("paper")),
        "mixed_monotone": record(mixed_monotone()),
        "jacobian_image": record(jacobian_image()),
    }


if __name__ == "__main__":
    out = Path(__file__).with_name("reference_grid_records.json")
    out.write_text(json.dumps(reference(), indent=1) + "\n")
    print(f"wrote {out}")
