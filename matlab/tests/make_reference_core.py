"""Write reference_core.json: the core records (roadmap M1.1) of small Python examples.

Run from the repository root:  python matlab/tests/make_reference_core.py
The MATLAB records (ddma.as_abstraction, ddma.model_guarantee, ...) must give the same
fields (run_core_tests.m). Only the fields that describe the guarantee are compared:
kinds, directions, witnesses, interfaces, sources, statuses, theory-register IDs
(``results``), assumption names and origins, confidences; numbers in assumption parameters
and statements are not.
"""

import json
from pathlib import Path

import numpy as np

from ddma import (
    BoundedDerivativeModel,
    PartitionedSimulatingMap,
    RectangularPartition,
    SymbolicAbstraction,
    affine_bounds,
    embedding_envelope,
    monotone_envelope,
    reach_avoid,
    safety,
)
from ddma.core import check_relation, estimated_bounds_assumptions, refine


def citation(c):
    return {"key": c.key, "location": c.location}


def assumption(a):
    return {
        "name": a.name,
        "origin": a.origin,
        "certified": bool(a.certified),
        "confidence": float(a.confidence),
        "violation": float(a.violation),
        "results": list(a.results),
    }


def claim(c):
    out = {"kind": c.kind}
    r = getattr(c, "relation", None)
    if r is not None:
        out["relation"], out["left"] = r.kind, r.left
    if hasattr(c, "specification"):
        out["specification"] = c.specification
    return out


def guarantee(g):
    return {
        "claim": claim(g.claim),
        "status": g.status,
        "confidence": float(g.confidence),
        "sources": [citation(s) for s in g.sources],
        "results": list(g.results),
        "assumptions": [assumption(a) for a in g.assumptions],
        "depends_on": [guarantee(d) for d in g.depends_on],
        "conditional": g.conditional(),
        "overall_confidence": g.overall_confidence(),
    }


def relation(r):
    if r is None:
        return None
    return {
        "kind": r.kind,
        "left": r.left,
        "output_match": r.output_match.name,
        "witness": r.witness.name,
        "interface": r.interface.name,
        "two_sided": bool(r.two_sided),
        "delta": float(r.precision.delta),
    }


def system(s):
    return {"class": type(s).__name__, "name": s.name, "output_n": len(s.output_space)}


def abstraction(a):
    return {
        "concrete": system(a.concrete),
        "abstract": system(a.abstract),
        "relation": relation(a.relation),
        "guarantees": [guarantee(g) for g in a.guarantees],
        "method": a.method.name,
        "steps": [abstraction(s) for s in a.steps],
        "conditional": a.conditional(),
        "overall_confidence": a.overall_confidence(),
    }


def _first_cell(P):
    target = np.zeros(P.n_cells, bool)
    target[0] = True
    return target


def refine_falsify():
    """M1.1b: refined inputs and falsifier counts on grid data both languages rebuild."""
    g, gu = np.linspace(0, 1, 15), np.linspace(0, 1, 5)
    Z = np.array(np.meshgrid(g, g, gu, indexing="ij")).reshape(3, -1).T
    Y = 0.5 * Z[:, :2] + 0.2 * Z[:, 2:] + 0.25
    Px = RectangularPartition.uniform([0, 0], [1, 1], [8, 8])
    Pu = RectangularPartition.uniform([0], [1], [3])
    S = PartitionedSimulatingMap.from_data(Z, Y, RectangularPartition.product(Px, Pu), 0.0, 0.01)
    A = SymbolicAbstraction(Px, Pu, S)
    a = A.as_abstraction()
    rc = refine(safety(A, np.ones(Px.n_cells, bool)), a)
    q = np.linspace(-0.05, 1.05, 9)
    P = np.array(np.meshgrid(q, q, indexing="ij")).reshape(2, -1).T
    inputs = [-1.0 if u is None else float(u[0]) for u in map(rc, P)]

    def counts(offset):
        rep = check_relation(a, lambda x, u, rng: 0.5 * x + 0.2 * u[0] + offset, states=P)
        out = {k: getattr(rep, k) for k in ("n_pairs", "n_moves", "skipped")}
        out.update(rep.n_violations)
        out["refuted"] = rep.refuted
        return out

    return {
        "inputs": inputs,
        "guarantee": guarantee(rc.guarantee),
        "falsify_true": counts(0.255),
        "falsify_wrong": counts(0.4),
    }


def main():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (400, 2))
    U = rng.uniform(0, 1, (400, 1))
    Xn = 0.5 * X + 0.3 * U + 0.05
    Px = RectangularPartition.uniform([0, 0], [1, 1], [4, 3])
    Pu = RectangularPartition.uniform([0], [1], [2])
    J = RectangularPartition.product(Px, Pu)
    S = PartitionedSimulatingMap.from_data(np.hstack([X, U]), Xn, J, 0.0, 0.01)
    A = SymbolicAbstraction(Px, Pu, S)
    G = affine_bounds(0.1 * np.eye(2), np.zeros((2, 1)))
    A_g = SymbolicAbstraction(Px, Pu, S, g_bounds=G, assumption=([0.25, -np.inf], [1.0, np.inf]))
    ctrl = safety(A, np.ones(Px.n_cells, bool))
    bdm = BoundedDerivativeModel.from_data(
        X, U, Xn, J, np.zeros((2, 2)), np.eye(2), np.zeros((2, 1)), np.ones((2, 1)),
        0.0, 0.01, method="growth",
    )  # fmt: skip
    S_est = PartitionedSimulatingMap.from_data(np.hstack([X, U]), Xn, J, 0.0, 0.01)
    S_est.assumption_records = estimated_bounds_assumptions(
        1000, 0.01, 2, np.zeros((2, 3)), np.ones((2, 3)), np.full(2, 0.01)
    )
    env_m = monotone_envelope(X, Xn, U, [0, 0], [0.01, 0.01], x_hi=[1, 1])
    env_f = monotone_envelope(X, Xn, U, [0, 0], [0.01, 0.01], x_hi=[1, 1], input_signs=[-1])
    S_flip = PartitionedSimulatingMap.from_data(
        np.hstack([X, U]), Xn, J, 0.0, 0.01, signs=np.array([[1, 0, 1], [0, 1, -1]])
    )
    env_b = embedding_envelope(
        X, Xn, U, 0.5 * np.eye(2), 0.5 * np.eye(2), 0.3 * np.ones((2, 1)), 0.3 * np.ones((2, 1)),
        [0, 0], [0.01, 0.01], x_lo=[0, 0], x_hi=[1, 1],
    )  # fmt: skip
    out = {
        "chain": abstraction(A.as_abstraction()),
        "chain_g_assumption": abstraction(A_g.as_abstraction()),
        "controller": guarantee(ctrl.guarantee),
        "psm": guarantee(S.guarantee),
        "bdm_growth": guarantee(bdm.guarantee),
        "estimated": guarantee(S_est.guarantee),
        "monotone_envelope": guarantee(env_m.guarantee),
        "monotone_envelope_flipped": guarantee(env_f.guarantee),
        "psm_flipped": guarantee(S_flip.guarantee),
        "reach_avoid": guarantee(reach_avoid(A, _first_cell(Px)).guarantee),
        "embedding_envelope": guarantee(env_b.guarantee),
        "refine_falsify": refine_falsify(),
    }
    path = Path(__file__).with_name("reference_core.json")
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
