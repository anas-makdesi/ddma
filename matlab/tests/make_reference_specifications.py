"""Write reference_specifications.json: specification records (roadmap MS.1).

Run from the repository root:  python matlab/tests/make_reference_specifications.py
run_specification_tests.m parses the same formulas and HOA automata and labels the same
grid with ddma.ltl_parse, ddma.ltl_nnf, ddma.hoa_read, ddma.cell_labels, ... and compares
the results with these values. Cell masks are written in MATLAB's column-major cell order;
automaton states stay 0-based here (MATLAB adds 1).
"""

import json
from pathlib import Path

import numpy as np

from ddma import RectangularPartition
from ddma.core import Box, FiniteSet, UnionSet, label_cells, parse_ltl, read_hoa

HERE = Path(__file__).resolve().parent
HOA_DIR = HERE.parent.parent / "tests" / "data" / "hoa"
HOA_FILES = ["rabin_explicit", "rabin_implicit", "tgba_aliases", "state_labels", "sequence"]

FORMULAS = [
    "G !avoid & G F target1 & G F target2",
    "!avoid U (target & !avoid)",
    "G safe",
    "!(a U b) -> (c W d) xor GFa",
    "!(a M b) | X !(a R b)",
    "a <-> !b",
    "[]<>a && <>[]!b",
    "a V b => true",
    '"Fuel" U "x y"',
    "X0 & F G1 | FALSE",
    "!(a & (b | !c))",
    "G(request -> F grant)",
]

GUARDS = [
    ("a & !b | c", ["a", "!b"]),
    ("a & !b | c", ["a"]),
    ("a & !b | c", ["c"]),
    ("!(a & b)", ["!a"]),
    ("!(a & b)", []),
    ("a -> b", ["!a"]),
    ("a xor b", ["a", "!b"]),
    ("a xor b", ["a"]),
    ("a | !a", []),
    ("true", []),
]

VALUATIONS = [("a & !b | c", ["a"]), ("a -> b", []), ("a xor b", ["a", "b"]), ("!(a | b)", ["b"])]


def to_matlab_order(mask, shape):
    """Reorder a cell mask from C order to column-major order."""
    n = int(np.prod(shape))
    perm = np.ravel_multi_index(np.unravel_index(np.arange(n), shape, order="F"), shape)
    return np.asarray(mask)[perm]


def reference() -> dict:
    out = {"formulas": [], "guards": [], "valuations": [], "automata": []}
    for text in FORMULAS:
        f = parse_ltl(text)
        g = f.nnf()
        out["formulas"].append(
            {
                "text": text,
                "spot": f.to_spot(),
                "nnf": g.to_spot(),
                "atoms": sorted(f.atoms()),
                "literals": sorted(g.literals()),
                "tree": f.to_dict(),
            }
        )
    for text, lits in GUARDS:
        out["guards"].append(
            {"guard": text, "literals": lits, "holds": parse_ltl(text).nnf().holds(lits)}
        )
    for text, val in VALUATIONS:
        out["valuations"].append(
            {"guard": text, "valuation": val, "value": parse_ltl(text).evaluate(val)}
        )
    for name in HOA_FILES:
        text = (HOA_DIR / f"{name}.hoa").read_text()
        A = read_hoa(text)
        d = A.to_dict()
        d["edges"] = [
            {"src": e.src, "dst": list(e.dst), "acc": sorted(e.acc), "guard": e.guard.to_spot()}
            for e in A.edges
        ]
        d["deterministic"] = A.is_deterministic()
        d["complete"] = A.is_complete()
        d["alternating"] = A.is_alternating
        d["hoa"] = A.to_hoa()
        d["text"] = text
        d["file"] = f"{name}.hoa"
        out["automata"].append(d)
    # steps of the sequence automaton
    A = read_hoa(HOA_DIR / "sequence.hoa")
    out["steps"] = [
        {"state": s, "letters": sorted(v), "mode": mode, "edges": [A.edges.index(e) for e in es]}
        for s, v, mode in [
            (0, {"target1"}, "exact"),
            (0, {"avoid", "target1"}, "exact"),
            (0, {"target1", "!avoid", "!target2"}, "conservative"),
            (0, {"!avoid", "!target2"}, "conservative"),
            (1, {"!avoid", "target2"}, "conservative"),
            (2, set(), "conservative"),
        ]
        for es in [A.step(s, v) if mode == "exact" else A.step_conservative(s, v)]
    ]
    # labels of a 2-D grid
    edges = [np.linspace(0, 4, 9), np.array([0.0, 0.5, 1.5, 2.0, 3.0, 4.0])]
    P = RectangularPartition(edges)
    props = {
        "A": Box([0.25, 0.2], [2.5, 2.0]),
        "O": UnionSet([Box([3, 3], [4, 4]), Box([0, 3.5], [1, 4])]),
        "P": FiniteSet([[0.1, 0.1], [2.0, 2.0]]),
    }
    L = label_cells(P, props)
    out["labels"] = {
        "edges": [e.tolist() for e in edges],
        "names": list(L.names),
        "inside": to_matlab_order(L.inside, P.shape).astype(int).tolist(),
        "outside": to_matlab_order(L.outside, P.shape).astype(int).tolist(),
        "partly": to_matlab_order(np.stack([L.partly(n) for n in L.names], axis=1), P.shape)
        .astype(int)
        .tolist(),
        "holds": {
            g: to_matlab_order(L.holds(parse_ltl(g)), P.shape).astype(int).tolist()
            for g in ("A & !O", "!(A | O)", "A -> P", "A | !A")
        },
    }
    return out


if __name__ == "__main__":
    path = HERE / "reference_specifications.json"
    path.write_text(json.dumps(reference(), indent=1) + "\n")
    print(f"wrote {path}")
