"""Majumdar, Ozay, Schmuck 2020 (HSCC), Example 5.1: which knowledge grids give a controller.

The system Sigma_1 of the source: states in [0, 3) x [0, 3), two inputs that shift the state
by +(0.4, 0.4) or -(0.4, 0.4) (modulo 3), and an output that only says which of the nine
1 x 1 blocks y_ij the state is in. The goal: from y_00, visit y_00 and y_22 infinitely often
(GF y_00 and GF y_22). The source reports (Sec. 5, Ex. 5.1) that a grid of size eta = 1 or
eta = 0.03 gives no controller, that a controller exists only when 0.2 is an integer
multiple of eta (0.2 = gcd(0.4, 1); "by inspection"), and that the knowledge-based
abstraction (KA) ends with blocks of size 0.2.

ddma builds its knowledge-box abstraction (``ddma.core.build_knowledge_abstraction``,
R-0076) for several knowledge grids and solves the generalized Büchi game. Deviations: the
shift does not wrap around (a step that would leave [0, 3]^2 is disabled; the controller
never needs to wrap), and the knowledge boxes are closed while the source's blocks are
half-open ([0, 1) and so on; ddma's reading quantizer is half-open too). A closed box over a
half-open knowledge set adds its upper faces, states that cannot occur; under a shift those
faces land on the next block and give branches the source does not have. With knowledge
cells of 0.2 and 0.1 this costs the controller (finding F-138). The source's grids are SCOTS
state grids with an output-feedback game; ddma's are knowledge grids. The claim compared is
the same: which grid sizes admit a controller.

Run:  python reproductions/hscc2020_majumdar.py
"""

import numpy as np

import ddma
from ddma.core import Box, BoxMeasurement, build_knowledge_abstraction

X = Box([0.0, 0.0], [3.0, 3.0])
INPUTS = np.array([[1.0], [-1.0]])  # u1: +(0.4, 0.4), u2: -(0.4, 0.4)
#: knowledge cells per axis and the source's verdict for that grid size (None: not stated;
#: the source says "only if", and KA's own blocks of 0.2 give a controller)
CASES = ((3, False), (15, True), (30, None), (45, None), (100, False))


class DiagonalShift:
    """Exact successor boxes of x + 0.4 u (1, 1) (a translation maps boxes to boxes)."""

    name = "diagonal shift"
    sources = ()

    def box_image(self, lo, hi, u):
        s = 0.4 * np.asarray(u, float)[:, :1]
        return np.asarray(lo, float) + s, np.asarray(hi, float) + s

    def assumption(self):
        return None


def solve(cells):
    """Knowledge abstraction with ``cells`` knowledge cells per axis; True when the start box
    of block y_00 is winning for GF y_00 and GF y_22."""
    abst = build_knowledge_abstraction(
        DiagonalShift(), BoxMeasurement(2, 0.0), X, INPUTS, [3, 3], [cells, cells], split=(0, 1)
    )
    y00 = abst.inside(Box([0.0, 0.0], [1.0, 1.0]))
    y22 = abst.inside(Box([2.0, 2.0], [3.0, 3.0]))
    ctrl = ddma.generalized_buchi(abst, [y00, y22])
    return abst, bool(ctrl.domain[abst.start[0]])


def main():
    print("Majumdar, Ozay, Schmuck 2020, Ex. 5.1: GF y00 and GF y22 from y00")
    print("source: a controller only if 0.2 is an integer multiple of the grid size (Ex. 5.1)")
    for cells, expected in CASES:
        abst, ok = solve(cells)
        print(
            f"  knowledge cell {3 / cells:.4f}: {abst.n_states} knowledge boxes, controller "
            f"{'found' if ok else 'not found'} (source: "
            f"{'not stated' if expected is None else 'yes' if expected else 'no'})"
        )


if __name__ == "__main__":
    main()
