"""Transition systems from networks (Yang, Mo, Tran and Xiang, ACC 2024, arXiv:2402.11739).

Part 1 needs no outside files. An own network learns a known curve-drawing system from a few runs,
as the source does with handwriting. The script then follows the source (cells from entropy, empty
halves deleted, loops deleted by counting samples, formulas read off the graph) and ddma (cells that
cover the box, proven edges, proofs that a cell is left, formulas for the system itself), and
compares both answers with simulated runs.

Part 2 (``--authors FOLDER``) redoes Fig. 1, Fig. 2 and Table I with the authors' stored networks,
cells and transitions: folder ``ACC2024/Results`` of
github.com/aicpslab/Abstraction-Toolbox-for-Neural-Transition-Systems, commit 3a5a226. The files
carry no licence, so they are not in ddma. The numbers are in docs/methods/yang2024transition.md.

Run:  python reproductions/acc2024_yang.py                     (about 5 s)
      python reproductions/acc2024_yang.py --train             (train the own network again)
      python reproductions/acc2024_yang.py --authors FOLDER    (about 10 s more, needs SciPy)
"""

import argparse
import io
import os
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np  # noqa: E402

from ddma.methods.network_transitions import (  # noqa: E402
    cell_transitions,
    entropy_partition,
    leaving_sets,
)
from ddma.methods.neural_abstraction import (  # noqa: E402
    NeuralAbstraction,
    TaylorBounds,
    certify_error,
)
from ddma.methods.neural_network import NeuralNetwork, fit_network  # noqa: E402
from ddma.synthesis.ctl import check_ctl  # noqa: E402

NETWORK = Path(__file__).resolve().parent / "data" / "acc2024_yang_network.npz"
LOOP = 100  # Assumption 2: keep a loop when one run has more samples than this in the cell


# ---------------------------------------------------------------------- the source's recipe
def source_graph(edges, occupied, runs, lo, hi):
    """The graph of the source: only the cells with samples, and the loop of a cell only when some
    run has more than LOOP samples strictly inside. ``(edges, kept loops)``."""
    E = edges[:-1, :-1] & occupied[:, None] & occupied[None]
    most = np.zeros(len(lo), int)
    for r in runs:
        most = np.maximum(most, np.all((r[:, None] > lo) & (r[:, None] < hi), axis=2).sum(axis=0))
    loop = np.diag(E) & (most > LOOP)
    np.fill_diagonal(E, loop)
    return E, loop


def follow(f, x, partition, steps):
    """Cells visited by runs from the rows of ``x`` (steps + 1, k); the outside is n_cells."""
    out = np.full((steps + 1, len(x)), partition.n_cells)
    for t in range(steps + 1):
        inside = partition.covers(x)
        out[t, inside] = partition.index_of(x[inside])
        x = f(x)
    return out


def draw(rng, lo, hi, k):
    return lo + (hi - lo) * rng.random((k, len(lo)))


def answer(check, q):
    return "yes" if check.yes[q] else "no" if check.no[q] else "undecided"


# ------------------------------------------------------------------------ part 1: own network
def curve(x):
    """One step of a system that draws a hook and comes to rest at 0."""
    a, b = x[:, 0], x[:, 1]
    return np.stack([a + 0.01 * (-a + 3 * b), b + 0.01 * (-b - a * a * b)], axis=1)


def own_network(rng, runs, lo, hi):
    """36 ReLU neurons trained on the motion in one step, half the points on the runs, half in the
    box, and 4 more that pass the state on: 40 as in the authors' files."""
    data = np.vstack(runs)

    def batch(rng, k):
        z = np.vstack([data[rng.integers(0, len(data), k // 2)], draw(rng, lo, hi, k // 2)])
        return z, curve(z) - z

    n = fit_network(None, lo, hi, (36,), rng=rng, iterations=8000, draw=batch)
    one = np.eye(2)
    return NeuralNetwork(
        [np.vstack([n.weights[0], one, -one]), np.hstack([n.weights[1], one, -one])],
        [np.r_[n.biases[0], np.zeros(4)], n.biases[1]],
    )


def part_1(train=False):
    rng = np.random.default_rng(3)
    lo, hi = np.array([-1.1, -0.25]), np.array([1.0, 1.0])
    runs = []
    for x in np.array([-0.9, 0.85]) + 0.05 * rng.standard_normal((7, 2)):
        r = [x[None]]
        for _ in range(999):
            r.append(curve(r[-1]))
        runs.append(np.vstack(r))
    if train:
        net = own_network(np.random.default_rng(4), runs, lo, hi)
        np.savez(NETWORK, W1=net.weights[0], W2=net.weights[1], b1=net.biases[0], b2=net.biases[1])
    with np.load(NETWORK) as z:
        net = NeuralNetwork([z["W1"], z["W2"]], [z["b1"], z["b2"]])
    cert = certify_error(curve, net, lo, hi, bounds=TaylorBounds(curve))
    X = np.vstack(runs)
    found = entropy_partition(X, lo, hi, gain=300 / len(X), min_side=0.01)
    P = found.partition
    c_lo, c_hi = P.cell_boxes(np.arange(P.n_cells))
    print("Part 1: an own network with 40 neurons for a known system, 7 runs of 1000 states")
    print(f"largest error of the network, proven on the box: {cert.epsilon.max():.5f}")
    print(
        f"cells: {P.n_cells}, of which {found.occupied.sum()} with samples "
        f"({100 * found.occupied_volume:.0f} % of the box); entropy {found.entropy:.2f} bits"
    )
    t0 = time.perf_counter()
    N = cell_transitions(net, P)  # the network
    S = cell_transitions(NeuralAbstraction(net, cert), P)  # the system, through the network
    print(f"(timing) edges: {time.perf_counter() - t0:.1f} s")
    for name, T in (("network", N), ("system", S)):
        print(
            f"edges from cells, {name}: {int(T.possible[:-1].sum())}, "
            f"of which {T.undecided} neither proven nor refuted"
        )
    proofs = S.leaving_proofs()
    left = np.zeros(P.n_cells, bool)
    for p in proofs:
        left |= p.states[:-1]
    G, kept = source_graph(N.possible[:, 0], found.occupied, runs, c_lo, c_hi)
    gone = found.occupied & ~kept
    print(
        f"loops deleted by counting samples: {gone.sum()}, of which {int((gone & ~left).sum())} "
        "without a proof that every run of the system leaves the cell"
    )

    # the network's runs and the cells the source keeps
    start = np.flatnonzero(found.occupied & (np.all((c_lo <= X[0]) & (X[0] < c_hi), axis=1)))[0]
    f = lambda x: net(x)  # noqa: E731
    cells = follow(f, draw(rng, c_lo[start], c_hi[start], 1000), P, 1500)
    empty = np.append(~found.occupied, True)
    print(
        f"1000 random starts in the first cell: {100 * empty[cells].any(axis=0).mean():.1f} % of "
        "the runs enter the part that the source deletes"
    )
    # questions about the first cell: "near" are the cells within 0.6 of the point of rest
    first_exit = cells[np.argmax(cells != start, axis=0), np.arange(1000)]
    nxt = int(np.bincount(first_exit).argmax())
    fine = P.split(np.arange(P.n_cells), axes=[0, 1]).split(np.arange(4 * P.n_cells), axes=[0, 1])
    t0 = time.perf_counter()
    F = cell_transitions(S.model, fine)
    levels = [(S, leaving_sets(S, 16) + proofs)]
    levels.append((F, leaving_sets(F, 16) + F.leaving_proofs()))
    print(f"(timing) finer cells: {time.perf_counter() - t0:.1f} s")

    def sets(partition):
        """The sets of the questions as cells of a partition finer than or equal to P."""
        a, b = partition.cell_boxes(np.arange(partition.n_cells))
        old = P.index_of(0.5 * (a + b))
        near = np.all(np.maximum(np.abs(a), np.abs(b)) <= 0.6, axis=1)
        return {
            "start": old == start, "next": old == nxt, "data": found.occupied[old], "near": near,
            "box": np.ones(partition.n_cells, bool),
        }  # fmt: skip

    alive = np.flatnonzero(found.occupied)
    graph = with_successors(G[alive][:, alive])
    here = int(np.flatnonzero(alive == start)[0])
    marks = sets(P)
    near = np.append(marks["near"], True)[cells].any(axis=0)
    sizes = f"ddma, {P.n_cells:<6d}ddma, {fine.n_cells:<6d}runs"
    print(f"question about the first cell          source's   {sizes}")
    print("                                          graph   cells       cells")
    for text, formula, share in (
        ("next other cell is the usual one", "A [ start U next ]", (first_exit == nxt).mean()),
        ("no run leaves the cells with samples", "AG data", 1 - empty[cells].any(axis=0).mean()),
        ("every run leaves the first cell", "AF !start", (cells != start).any(axis=0).mean()),
        ("every run comes near rest or leaves the box", "AF (near | !box)", near.mean()),
    ):
        r = check_ctl(graph, formula, {k: v[alive] for k, v in marks.items()}, exact=True)
        ours = []
        for T, facts in levels:
            m = sets(T.partition)
            c = T.check(formula, m, progress=facts)
            yes, no = c.yes[:-1][m["start"]], c.no[:-1][m["start"]]
            ours.append("yes" if yes.all() else "no" if no.all() else "undecided")
        print(f"{text:44s}{answer(r, here):4s}{ours[0]:>11s}{ours[1]:>12s}{100 * share:9.1f} %")


def with_successors(E):
    """The graph as a table; a cell that lost its only successor, its loop, gets it back."""
    E = E.copy()
    dead = ~E.any(axis=1)
    E[dead, dead] = True
    return _table(E)


def _table(E):
    from ddma.core.finite_model.finite import ExplicitTransitions

    ptr = np.r_[0, E.sum(axis=1).cumsum()]
    return ExplicitTransitions(np.ones((len(E), 1), bool), ptr, np.nonzero(E)[1])


# ------------------------------------------------------------------ part 2: the authors' files
def load(path):
    """``(network, data)`` of one of the authors' MAT files. The network sits in MATLAB's store of
    class objects, which SciPy keeps as bytes: the first two pairs of matrices are the weights and
    the biases."""
    import scipy.io
    from scipy.io.matlab._mio5 import MatFile5Reader

    s = scipy.io.loadmat(path, squeeze_me=True)
    raw = scipy.io.loadmat(path)["__function_workspace__"].tobytes()
    reader = MatFile5Reader(io.BytesIO(b"\0" * 124 + raw[:4] + raw[8:]), struct_as_record=True)
    reader.initialize_read()
    reader.mat_stream.seek(128)
    found = []

    def walk(z):
        z = getattr(z, "_ObjectMetadata", z)
        if not isinstance(z, np.ndarray):
            return
        if z.dtype.names:
            for name in z.dtype.names:
                for v in z[name].flat:
                    walk(v)
        elif z.dtype == object:
            if z.shape == (1, 2) and all(
                isinstance(v, np.ndarray) and v.dtype.kind == "f" for v in z.flat
            ):
                found.append([np.atleast_2d(v) for v in z.flat])
            for v in z.flat:
                walk(v)

    header, _ = reader.read_var_header()
    walk(reader.read_var_array(header, process=False))
    return NeuralNetwork(found[0], found[1]), s


#: shape: cells in Sec. IV
SHAPES = {"Angle": 28, "PShape": 27, "CShape": None, "LShape": None, "Spoon": None}


def part_2(folder):
    print("\nPart 2: the authors' stored networks, cells and transitions")
    print("shape   cells with samples   edges          edges equal   loops   loops   deleted loops")
    print("        paper file  ddma     file   ddma    to the file   file    kept    without proof")
    kept_for_table = {}
    for name, paper in SHAPES.items():
        net, s = load(Path(folder) / f"{name}.mat")
        X = s["xsn"].T
        found = entropy_partition(
            X, s["lowerbound"], s["upperbound"], gain=300 / len(X), min_side=0.01
        )
        P = found.partition
        lo, hi = P.cell_boxes(np.arange(P.n_cells))
        theirs = np.array(list(s["intervals"]))  # (cells, axes, ends)
        gap = np.abs(theirs[:, None, :, 0] - lo) + np.abs(theirs[:, None, :, 1] - hi)
        gap = gap.max(axis=-1)
        at = gap.argmin(axis=1)  # our number of each of their cells
        same = gap.min() < 1e-12 and gap.min(axis=1).max() < 1e-12
        same &= sorted(at) == list(np.flatnonzero(found.occupied))
        T = cell_transitions(net, P)
        proofs = T.leaving_proofs()
        left = np.zeros(P.n_cells, bool)
        for p in proofs:
            left |= p.states[:-1]
        E = T.possible[:, 0][at][:, at]
        file = s["IntersectSet"].astype(bool)
        scale = s["ps_input"]["xmax"].item(), s["ps_input"]["xmin"].item()
        runs = [2 * (d["pos"].item().T - scale[1]) / (scale[0] - scale[1]) - 1 for d in s["demos"]]
        _, kept = source_graph(T.possible[:, 0], found.occupied, runs, lo, hi)
        kept, proven = kept[at], left[at]
        print(
            f"{name:8s}{paper or '-':>5} {len(theirs):4d} {found.occupied.sum():5d}"
            f"{' ' if same else '!'}"
            f"{file.sum():9d} {E.sum():6d}{'yes' if np.array_equal(E, file) else 'NO':>12s}"
            f"{int(np.trace(file)):9d}{int(kept.sum()):8d}{int((~kept & ~proven).sum()):12d}"
        )
        print(
            f"        cells with samples cover {100 * found.occupied_volume:.1f} % of the box; "
            f"loops kept: {(np.flatnonzero(kept) + 1).tolist()}, of which proven to be left: "
            f"{(np.flatnonzero(kept & proven) + 1).tolist()}"
        )
        kept_for_table[name] = (net, T, proofs, at, file, kept, lo, hi)

    rng = np.random.default_rng(0)
    print("\nTable I (cell numbers of the source)")
    print("formula                                  paper   graph of Fig. 2   all states   runs")
    for name, start, text, formula, need in (
        ("Angle", 28, "phi_1: some run reaches P12", "EF P12", ("P12",)),
        ("Angle", 27, "phi_1: some run reaches P12", "EF P12", ("P12",)),
        ("Angle", 28, "phi_2: next step in P25", "AX P25", ("P25",)),
        ("Angle", 27, "phi_2: next step in P25", "AX P25", ("P25",)),
        ("Angle", 28, "phi_2: next other cell is P25", "A [ P28 U P25 ]", ("P28", "P25")),
        ("PShape", 4, "phi_3: some run stays in P4 until P16", "E [ P4 U P16 ]", ("P4", "P16")),
        ("PShape", 26, "phi_3: some run stays in P4 until P16", "E [ P4 U P16 ]", ("P4", "P16")),
        ("PShape", 26, "phi_3: that happens some day", "EF E [ P4 U P16 ]", ("P4", "P16")),
    ):
        net, T, proofs, at, file, kept, lo, hi = kept_for_table[name]
        graph = file.copy()
        np.fill_diagonal(graph, kept)
        k = len(at)
        numbers = {p: int(p[1:]) - 1 for p in need}
        marks = {p: np.arange(k) == i for p, i in numbers.items()}
        r = check_ctl(with_successors(graph), formula, marks, exact=True)
        ours = T.check(formula, {p: [at[i]] for p, i in numbers.items()}, progress=proofs)
        q = at[start - 1]
        cells = follow(net, draw(rng, lo[q], hi[q], 1000), T.partition, 3000)
        goal = at[numbers[need[-1]]]
        if formula == "AX P25":
            share = (cells[1] == goal).mean()
        elif formula == "EF P12":
            share = (cells == goal).any(axis=0).mean()
        elif formula.startswith("EF E"):
            share = ((cells[:-1] == at[numbers["P4"]]) & (cells[1:] == goal)).any(axis=0).mean()
        else:  # until: the first cell other than the one before U
            stay = cells != at[numbers[need[0]]]
            share = (cells[stay.argmax(axis=0), np.arange(1000)] == goal).mean()
        print(
            f"{name + ', P' + str(start):12s}{text:40s}{'true':>5s}"
            f"{answer(r, start - 1):>10s}{answer(ours, q):>16s}{100 * share:9.1f} %"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--authors", help="folder with the authors' result files")
    parser.add_argument("--train", action="store_true", help="train the own network again")
    args = parser.parse_args()
    part_1(args.train)
    if args.authors:
        part_2(args.authors)
