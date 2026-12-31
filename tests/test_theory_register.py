"""The code's guarantee labels agree with the theory register (docs/theory/index.md).

Every theory-register ID that code or a guarantee cites exists in the register; a guarantee
that rests on a new result is ``new_unproven``; a published ID has a public page; new
results are cited in code as "new, unproven (R-00xx)" and have no public page.
"""

import re
from pathlib import Path

import numpy as np
import pytest

from ddma import (
    BoundedDerivativeModel,
    FinitePointPartition,
    GrowthMap,
    MinimalSimulatingMap,
    PartitionedSimulatingMap,
    RectangularPartition,
    SymbolicAbstraction,
    core,
    embedding_envelope,
    monotone_envelope,
    reach_avoid,
    safety,
)
from ddma import comparison as cmp
from ddma.core import Box, LinearSystem, refine
from ddma.core.guarantee.guarantees import NEW_RESULTS, RESULT_ID

ROOT = Path(__file__).resolve().parents[1]
ID = re.compile(r"R-\d{4}")


def register():
    """(published, new, retired IDs) from the three tables of docs/theory/index.md."""
    text = (ROOT / "docs" / "theory" / "index.md").read_text()
    pub_part, rest = text.split("## New results", 1)
    new_part, retired_part = rest.split("## Retired IDs", 1)
    pub = set(re.findall(r"^\| \[(R-\d{4})\]", pub_part, re.M))
    new = set(re.findall(r"^\| (R-\d{4}) \|", new_part, re.M))
    retired = set(re.findall(r"^\| (R-\d{4}) \|", retired_part, re.M))
    return pub, new, retired


PUBLISHED, NEW, RETIRED = register()


def test_register_tables_and_pages():
    assert PUBLISHED and NEW and not PUBLISHED & NEW
    assert {"R-0015", "R-0016"} <= RETIRED and not RETIRED & (PUBLISHED | NEW)
    assert NEW_RESULTS == NEW
    ml = (ROOT / "matlab" / "+ddma" / "+internal" / "new_results.m").read_text()
    assert set(ID.findall(ml)) == NEW
    pages = {p.stem for p in (ROOT / "docs" / "theory").glob("R-*.md")}
    assert pages == PUBLISHED  # new results have no public page


def _code_files():
    for d, pat in (("src", "*.py"), ("matlab", "*.m"), ("src", "*.json")):
        yield from (ROOT / d).rglob(pat)


def test_ids_cited_in_code_are_registered():
    for f in _code_files():
        text = f.read_text(errors="ignore")
        for rid in ID.findall(text):
            assert rid in PUBLISHED | NEW, f"{f}: {rid} is not in the register"
        for rid in re.findall(r"new, (?:unproven|reviewed) \((R-\d{4})", text):
            assert rid in NEW, f"{f}: {rid} is cited as new but the register says published"


def _all_guarantees():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (400, 2))
    U = rng.uniform(0, 1, (400, 1))
    Xn = 0.5 * X + 0.3 * U + 0.05
    Z = np.hstack([X, U])
    Px = RectangularPartition.uniform([0, 0], [1, 1], [4, 3])
    Pu = RectangularPartition.uniform([0], [1], [2])
    J = RectangularPartition.product(Px, Pu)
    S = PartitionedSimulatingMap.from_data(Z, Xn, J, 0.0, 0.01)
    S_flip = PartitionedSimulatingMap.from_data(
        Z, Xn, J, 0.0, 0.01, signs=np.array([[1, 0, 1], [0, 1, -1]])
    )
    bdm = BoundedDerivativeModel.from_data(
        X, U, Xn, J, np.zeros((2, 2)), np.eye(2), np.zeros((2, 1)), np.ones((2, 1)),
        0.0, 0.01, method="growth",
    )  # fmt: skip
    gm = GrowthMap.from_data(Z, Xn[:, 0], J, [0, 0, 0], [1, 1, 1], 0.0, 0.01)
    msm = MinimalSimulatingMap(Z, Xn, 0.0, 0.01, signs=[1, -1, 1])
    out = [m.guarantee for m in (S, S_flip, bdm, gm, msm)]
    abstractions = [
        SymbolicAbstraction(Px, Pu, S),
        SymbolicAbstraction(Px, Pu, S_flip),
        SymbolicAbstraction(Px, Pu, bdm),
        SymbolicAbstraction(Px, Pu, S, assumption=([0.25, -np.inf], [1.0, np.inf])),
        SymbolicAbstraction(Px, FinitePointPartition([[0.2], [0.7]]), S),
    ]
    lin = LinearSystem(
        np.diag([0.5, 0.6]), [[0.2], [0.3]], Box([0, 0], [1, 1]), Box([0], [1]), name="lin"
    )
    abstractions.append(SymbolicAbstraction(Px, Pu, lin))
    target = np.zeros(Px.n_cells, bool)
    target[0] = True
    for A in abstractions:
        a = A.as_abstraction()
        out += list(a.guarantees)
        ctrl = safety(A, np.ones(Px.n_cells, bool))
        out.append(ctrl.guarantee)
        out.append(reach_avoid(A, target).guarantee)
        if A.U is Pu:
            out.append(refine(ctrl, a).guarantee)
    out.append(monotone_envelope(X, Xn, U, [0, 0], [0.01, 0.01], x_hi=[1, 1]).guarantee)
    out.append(
        monotone_envelope(X, Xn, U, [0, 0], [0.01, 0.01], x_hi=[1, 1], input_signs=[-1]).guarantee
    )
    args = (0.5 * np.eye(2), 0.5 * np.eye(2), 0.3 * np.ones((2, 1)), 0.3 * np.ones((2, 1)))
    out.append(embedding_envelope(X, Xn, U, *args, x_lo=[0, 0], x_hi=[1, 1]).guarantee)
    out.append(
        embedding_envelope(
            X, Xn, U, *args, [0, 0], [0.01, 0.01], x_lo=[0, 0], x_hi=[1, 1]
        ).guarantee
    )
    est = core.estimated_bounds_assumptions(100, 0.05, 2, np.zeros((2, 3)), np.ones((2, 3)), 0)
    S.assumption_records = est
    out.append(SymbolicAbstraction(Px, Pu, S).as_abstraction().guarantee)
    from ddma.methods import bound_estimators as be

    slope = be.max_slope_lipschitz(Z, Xn, 0.0, rng=rng)
    out.append(slope.as_guarantee())
    out.append(be.validate_on_holdout(slope, Z, Xn, rng).as_guarantee())
    S.assumption_records = (slope.as_assumption(),)
    out.append(SymbolicAbstraction(Px, Pu, S).as_abstraction().guarantee)
    return out


@pytest.fixture(scope="module")
def guarantees():
    return [g for top in _all_guarantees() for g in top.chain()]


def test_every_guarantee_label_matches_the_register(guarantees):
    seen = set()
    for g in guarantees:
        ids = set(g.results) | {r for a in g.assumptions for r in a.results}
        assert ids <= PUBLISHED | NEW, ids - PUBLISHED - NEW
        if ids & NEW:
            assert g.status == "new_unproven", (g.describe(), g.results)
        for rid in set(g.results) & NEW:
            assert rid in g.note, f"{rid} is not named in the note: {g.note}"
        seen |= ids
    # the scenarios above reach the IDs the code uses
    assert {"R-0001", "R-0002", "R-0003", "R-0004", "R-0005", "R-0006", "R-0008"} <= seen
    # R-0013: static refinement on abstractions that are not the thesis Thm. 3 chain (models)
    assert {"R-0010", "R-0011", "R-0013", "R-0017"} <= seen
    # reach-avoid on ddma's cells rests on published results only
    assert "R-0014" not in seen
    assert {"R-0018", "R-0019", "R-0022", "R-0023", "R-0024", "R-0039"} <= seen


def test_labels_reach_dicts_and_summaries(guarantees):
    g = next(g for g in guarantees if g.results)
    assert g.to_dict()["results"] == list(g.results)
    assert cmp.GuaranteeSummary.from_guarantee(g).results == g.results
    assert core.relation_kind("alternating_simulation").compose_results == ("R-0003",)
    with pytest.raises(ValueError):
        core.Guarantee(core.ModelContainment(), results=("thm 3",))
    with pytest.raises(ValueError):
        core.Assumption("x", results=("R-12",))
    with pytest.raises(ValueError):
        cmp.GuaranteeSummary("x", results=("R-1",))
    # a new result cited by an assumption makes the guarantee unproven
    a = core.Assumption("x", results=("R-0017",))
    src = (core.Citation("k"),)
    assert core.Guarantee(core.ModelContainment(), (a,), sources=src).status == "new_unproven"
    with pytest.raises(ValueError):
        core.Guarantee(core.ModelContainment(), (a,), sources=src, status="published")
    assert RESULT_ID.fullmatch("R-0002")


def test_model_results_ids_and_order():
    """R-0023 / R-0024 name the model's own result, before R-0019 for flipped signs; not
    cited when estimated assumption records replace the model's assumptions."""
    rng = np.random.default_rng(0)
    Z = rng.uniform(0, 1, (50, 2))
    R = (Z[:, :1] - Z[:, 1:]) + 0.01 * rng.uniform(-1, 1, (50, 1))
    P = RectangularPartition.uniform([0, 0], [1, 1], [3, 3])
    for signs, extra in (([[1, 1]], ()), ([[1, -1]], ("R-0019",))):
        msm = MinimalSimulatingMap(Z, R, [-0.01], [0.01], signs=signs)
        psm = PartitionedSimulatingMap.from_data(Z, R, P, [-0.01], [0.01], signs=signs)
        assert msm.guarantee.results == ("R-0023",) + extra
        assert psm.guarantee.results == ("R-0024",) + extra
    psm.assumption_records = core.estimated_bounds_assumptions(
        100, 0.01, 1, np.zeros((1, 2)), np.ones((1, 2)), [0.01]
    )
    assert "R-0024" not in psm.guarantee.results
