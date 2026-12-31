"""SCOTS v0.2 as an outside abstraction tool: its files in and out of ddma.

SCOTS ([rungger2016scots]) computes the grid abstraction of a sampled system from a growth
bound (Sec. 2.1, Alg. 1: per cell centre ``c`` and input ``u`` the box
``phi(tau, c, u) +- (beta(eta/2 + z, u) + z)``; its successors are the cells the box meets,
and a pair whose box is not strictly inside the grid box gets no successors) and solves
reachability and invariance games on it (Sec. 2.3). The abstraction is related to the
sampled system by a feedback refinement relation ([rungger2016scots] Sec. 2.1, by "a similar
line of reasoning as" [reissig2017feedback] Thm. VIII.4), given that ``beta`` is a growth
bound on the cells enlarged by ``z`` and ``phi`` the exact solution.

ddma talks to SCOTS through SCOTS's own text files (``.scs``, written and read by SCOTS's
``write_to_file`` / ``read_from_file``), never by linking it:

- :func:`read_scs` / :func:`write_scs` parse and write the file format; typed readers and
  writers for the three records ddma needs: :class:`UniformGrid`, :class:`TransitionFunction`
  (sparse, predecessor lists per (target, input)) and :class:`WinningDomain` (a static
  controller's domain and inputs).
- :func:`import_abstraction` turns a SCOTS transition function into a
  :class:`ddma.methods.symbolic.GridAbstraction` with exact successor rows, so every ddma solver
  and comparison runs on SCOTS's abstraction; :func:`export_abstraction` does the reverse
  for any ddma grid abstraction.
- :func:`solve_with_scots` runs SCOTS's game solvers on any ddma grid abstraction through
  the small driver ``ddma_scots_solve`` (C++ source shipped with ddma, compiled against the
  SCOTS headers by :func:`build_drivers`); :func:`run_vehicle` runs SCOTS's abstraction of
  the vehicle of [reissig2017feedback] Sec. IX-A (driver ``ddma_scots_vehicle``).

Index conventions. SCOTS numbers grid points with the *first* coordinate fastest
(``id = sum_k i_k NN_k``, ``NN_0 = 1``), ddma numbers cells in C order (last coordinate
fastest). Every reader and writer here converts, so arrays handed to the user are always in
ddma order; :meth:`UniformGrid.to_ddma` and :meth:`UniformGrid.to_scots` convert by hand.
A SCOTS grid point is the *centre* of a cell of width ``eta``; ``LOWER_LEFT`` and
``UPPER_RIGHT`` are the first and last centres, not the corners of the grid box.

What SCOTS's files do not say: a reachability winning domain written by SCOTS leaves out
the target cells themselves (their entry is the "losing" marker; the solver starts from them
with value 0); :class:`WinningDomain` keeps the file as written and :func:`solve_with_scots`
adds the target back. SCOTS's integrator for the centre successors is the user's (the
examples use a fixed-step Runge-Kutta scheme) and its error is not bounded, so an imported
abstraction is conditional (assumption ``outside_tool_abstraction``, not certified).

Licence: SCOTS v0.1 is BSD-3-Clause (Hybrid Control Systems Group, TU Munich,
``gitlab.lrz.de/hcs/SCOTS``). The v0.2 repository of the authors is no longer public; the
copy ddma's CI builds (``github.com/mahendrasinghtomar/SCOTSv0.2_Copy``) carries no licence
file. ddma ships none of SCOTS's code: CI downloads it, compiles ddma's drivers against it
and exchanges files.
"""

from __future__ import annotations

import dataclasses
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from ...core import Assumption, Citation

__all__ = [
    "SCOTS_FIELDS",
    "ScotsAbstraction",
    "ScotsSystem",
    "ScsBlock",
    "TransitionFunction",
    "UniformGrid",
    "WinningDomain",
    "abstract_with_scots",
    "axis_grid",
    "build_drivers",
    "driver_path",
    "export_abstraction",
    "import_abstraction",
    "read_controller",
    "read_scs",
    "read_transition_function",
    "read_uniform_grid",
    "read_winning_domain",
    "rk4_period",
    "run_vehicle",
    "scots_post",
    "solve_with_scots",
    "write_scs",
    "write_transition_function",
    "write_uniform_grid",
]

SCOTS = "rungger2016scots"
SCOTS_SOURCE = Citation(SCOTS, "Sec. 2.1, Alg. 1 (abstraction); Sec. 2.3 (games)")
FRR_SOURCE = Citation("reissig2017feedback", "Defs. VIII.2, VIII.3, Thm. VIII.4")
VERSION = "v0.2"
#: the C++ drivers shipped with ddma (compiled against SCOTS by :func:`build_drivers`)
DRIVERS = ("ddma_scots_solve", "ddma_scots_vehicle", "ddma_scots_abstract")
_CPP_DIR = Path(__file__).with_name("scots_cpp")


# ---------------------------------------------------------------------------- file format
@dataclasses.dataclass
class ScsBlock:
    """One object of a ``.scs`` file: the lines from one ``#TYPE:`` to the next.

    ``type``: the type name (``UNIFORMGRID``, ``TRANSITIONFUNCTION``, ``WINNINGDOMAIN``,
    ``STATICCONTROLLER``, ...); ``label``: a ``#SCOTS:`` text line directly before the type
    line (``STATE_SPACE`` / ``INPUT_SPACE`` in a controller file);
    ``texts``: the ``#SCOTS:`` lines inside the block; ``members``: ``#MEMBER:`` values as
    strings; ``vectors`` and ``arrays``: ``#VECTOR:`` and ``#ARRAY:`` payloads (SCOTS reads
    the two with different calls) as integer arrays when all entries are integers, else
    float arrays;
    ``matrices``: ``#MATRIX:`` payloads as ``(shape, rows)`` with ``rows`` a list of integer
    arrays (one per line, as written)."""

    type: str
    label: str = ""
    texts: list = dataclasses.field(default_factory=list)
    members: dict = dataclasses.field(default_factory=dict)
    vectors: dict = dataclasses.field(default_factory=dict)
    arrays: dict = dataclasses.field(default_factory=dict)
    matrices: dict = dataclasses.field(default_factory=dict)


_HEADER = re.compile(r"^#(SCOTS|TYPE|MEMBER|VECTOR|ARRAY|MATRIX|BEGIN):(.*)$", re.M)


def _numbers(payload: str) -> np.ndarray:
    """The numbers of a vector payload: integers as int64 when they all are, else floats."""
    s = payload.strip()
    if not s:
        return np.zeros(0, np.int64)
    if re.search(r"[.eEn]", s):  # a decimal point, exponent, inf or nan
        return np.array(s.split(), dtype=float)
    return np.array(s.split(), dtype=np.int64)


def read_scs(path) -> list[ScsBlock]:
    """Parse a SCOTS ``.scs`` text file (the ``FileWriter`` format of SCOTS v0.2) into its
    blocks, in file order. ``path`` may omit the ``.scs`` extension."""
    p = Path(path)
    if not p.exists() and p.suffix != ".scs":
        p = p.with_name(p.name + ".scs")
    return parse_scs(p.read_text())


def parse_scs(text: str) -> list[ScsBlock]:
    """Parse the text of a ``.scs`` file (see :func:`read_scs`)."""
    blocks: list[ScsBlock] = []
    label = ""
    pos = 0
    pending = None  # (kind, name) of a header waiting for its payload
    while True:
        m = _HEADER.search(text, pos)
        if m is None:
            break
        kind, rest = m.group(1), m.group(2).strip()
        pos = m.end()
        if kind == "SCOTS":
            if rest.startswith("v"):  # the version line
                continue
            # a text line followed (after the version line, if any) by #TYPE labels that
            # block (STATE_SPACE / INPUT_SPACE); any other text belongs to the current block
            after = text[pos + 1 : pos + 1 + 64]
            if after.startswith("#TYPE:") or re.match(r"#SCOTS:v[^\n]*\n#TYPE:", after):
                label = rest
            elif blocks:
                blocks[-1].texts.append(rest)
        elif kind == "TYPE":
            blocks.append(ScsBlock(type=rest, label=label))
            label = ""
        elif kind == "MEMBER":
            nl = text.find("\n", pos + 1)
            value = text[pos + 1 : nl if nl >= 0 else len(text)].strip()
            _current(blocks, kind).members[rest] = value
            pos = nl if nl >= 0 else len(text)
        elif kind in ("VECTOR", "ARRAY", "MATRIX"):
            pending = (kind, rest)
        elif kind == "BEGIN":
            if pending is None:
                raise ValueError("SCOTS file: #BEGIN without a #VECTOR/#ARRAY/#MATRIX header")
            end = text.find("\n#END", pos)
            if end < 0:
                raise ValueError(f"SCOTS file: no #END for {pending[1]}")
            payload = text[pos:end]
            kind0, name = pending
            block = _current(blocks, kind0)
            if kind0 == "MATRIX":
                shape = tuple(int(v) for v in rest.split())
                rows = [np.array(line.split(), np.int64) for line in payload.split("\n")]
                block.matrices[name] = (shape, [r for r in rows if r.size])
            else:
                values = _numbers(payload)
                if values.size != int(rest):
                    raise ValueError(
                        f"SCOTS file: {name} announces {rest} entries, holds {values.size}"
                    )
                (block.vectors if kind0 == "VECTOR" else block.arrays)[name] = values
            pending = None
            pos = end + 5
    return blocks


def _current(blocks, kind) -> ScsBlock:
    if not blocks:
        raise ValueError(f"SCOTS file: #{kind} before any #TYPE line")
    return blocks[-1]


def _fmt(v) -> str:
    if isinstance(v, (float, np.floating)):
        return repr(float(v))  # shortest string that reads back to the same double
    return str(int(v)) if isinstance(v, (int, np.integer, bool, np.bool_)) else str(v)


def write_scs(path, blocks, *, append: bool = False) -> Path:
    """Write blocks in SCOTS's ``FileWriter`` format (``#SCOTS:v0.2``, ``#TYPE:``,
    ``#MEMBER:``, ``#VECTOR:``, ``#ARRAY:``, ``#BEGIN:`` / ``#END``), so SCOTS's
    ``read_from_file`` reads it. ``.scs`` is appended to ``path``
    when missing. Matrices are written as ``#MATRIX:`` with their rows as given."""
    p = Path(path)
    if p.suffix != ".scs":
        p = p.with_name(p.name + ".scs")
    out = []
    for b in blocks:
        if b.label:
            out.append(f"#SCOTS:{b.label}")
        out.append(f"#SCOTS:{VERSION}")
        out.append(f"#TYPE:{b.type}")
        for t in b.texts:
            out.append(f"#SCOTS:{t}")
        for k, v in b.members.items():
            out += [f"#MEMBER:{k}", _fmt(v)]
        for tag, k, v in [("VECTOR", *kv) for kv in b.vectors.items()] + [
            ("ARRAY", *kv) for kv in b.arrays.items()
        ]:
            v = np.asarray(v)
            out += [f"#{tag}:{k}", f"#BEGIN:{v.size}"]
            if v.size:
                if v.dtype.kind == "f":
                    out.append("\n".join(repr(float(x)) for x in v))
                else:
                    out.append("\n".join(map(str, v.astype(np.int64).tolist())))
            out.append("#END")
        for k, (shape, rows) in b.matrices.items():
            out += [f"#MATRIX:{k}", "#BEGIN:" + " ".join(map(str, shape))]
            out += [" ".join(map(str, np.asarray(r).tolist())) + " " for r in rows]
            out.append("#END")
    with open(p, "a" if append else "w") as fh:
        fh.write("\n".join(out) + "\n")
    return p


def _one(blocks, type_, path) -> ScsBlock:
    found = [b for b in blocks if b.type == type_]
    if len(found) != 1:
        raise ValueError(f"{path}: expected one {type_} block, found {len(found)}")
    return found[0]


# ---------------------------------------------------------------------------- uniform grid
@dataclasses.dataclass(frozen=True, eq=False)
class UniformGrid:
    """A SCOTS uniform grid: grid points ``lower_left + k * eta``, ``k = 0..n-1`` per axis,
    each the centre of the cell ``x + [-eta/2, eta/2]``.

    ``eta``, ``lower_left``, ``upper_right``: arrays of the grid's dimension (first and last
    centres, as SCOTS writes them)."""

    eta: np.ndarray
    lower_left: np.ndarray
    upper_right: np.ndarray

    def __post_init__(self):
        for f in ("eta", "lower_left", "upper_right"):
            object.__setattr__(self, f, np.atleast_1d(np.asarray(getattr(self, f), float)))
        if not (self.eta.shape == self.lower_left.shape == self.upper_right.shape):
            raise ValueError("eta, lower_left and upper_right must have the same length")
        if np.any(self.eta <= 0) or np.any(self.upper_right < self.lower_left):
            raise ValueError("a grid needs positive eta and lower_left <= upper_right")

    def __eq__(self, other):
        """Same grid points: same shape, and eta and the first point equal up to 1e-9 of
        eta (SCOTS writes values that differ from a fresh computation by a few ulp)."""
        if not isinstance(other, UniformGrid) or self.shape != other.shape:
            return False
        tol = 1e-9 * self.eta
        return bool(
            np.all(np.abs(self.eta - other.eta) <= tol)
            and np.all(np.abs(self.lower_left - other.lower_left) <= tol)
        )

    def __hash__(self):
        return hash(self.shape)

    @classmethod
    def scots(cls, lb, ub, eta) -> UniformGrid:
        """The grid SCOTS's constructor ``UniformGrid(dim, lb, ub, eta)`` builds: grid points
        are the integer multiples of ``eta`` in ``[lb, ub]`` (with SCOTS's rounding
        heuristic: ``eta * 1e-10`` grid steps of slack)."""
        lb, ub, eta = (np.atleast_1d(np.asarray(a, float)) for a in (lb, ub, eta))
        if np.any(eta <= 0) or np.any(lb > ub):
            raise ValueError("SCOTS grid: eta must be positive and lb <= ub")
        delta = eta / 1e10

        def llround(a):  # round half away from zero (std::llround) for a > -0.5
            f = np.floor(a)
            return f + (a - f >= 0.5)

        sl, su = np.sign(lb), np.sign(ub)
        no_l = llround(np.abs(lb) / eta + sl * (0.5 - delta))
        no_u = llround(np.abs(ub) / eta - su * (0.5 - delta))
        first = sl * no_l * eta
        n = su * no_u - sl * no_l + 1
        return cls(eta, first, first + (n - 1) * eta)

    @classmethod
    def from_partition(cls, X) -> UniformGrid:
        """The grid of the cell centres of a uniform :class:`ddma.RectangularPartition`."""
        lo, hi, shape = np.asarray(X.lo, float), np.asarray(X.hi, float), np.asarray(X.shape)
        if getattr(X, "lattice_edges", None) is not None:
            raise ValueError(
                "SCOTS needs a uniform grid; a ddma.ClippedGrid (a centred grid cut to X) has "
                "smaller face cells: export the uncut grid (option grid='centred_unclipped')"
            )
        if not all(getattr(X, "_uniform", [True])):
            raise ValueError("SCOTS needs a uniform grid")
        eta = (hi - lo) / shape
        return cls(eta, lo + eta / 2, hi - eta / 2)

    @property
    def dim(self) -> int:
        """Dimension of the grid."""
        return int(self.eta.size)

    @property
    def shape(self) -> tuple:
        """Grid points per axis."""
        return tuple(int(k) for k in np.rint((self.upper_right - self.lower_left) / self.eta) + 1)

    @property
    def size(self) -> int:
        """Total number of grid points."""
        return int(np.prod(self.shape))

    def partition(self):
        """The cells as a uniform :class:`ddma.RectangularPartition` (flat indices in C
        order, the cell of grid point ``x`` is ``x + [-eta/2, eta/2]``)."""
        from ...core.finite_model.rectangular import RectangularPartition

        h = self.eta / 2
        return RectangularPartition.uniform(self.lower_left - h, self.upper_right + h, self.shape)

    def points(self) -> np.ndarray:
        """The grid points (size, dim) in ddma (C) order."""
        axes = [self.lower_left[k] + self.eta[k] * np.arange(n) for k, n in enumerate(self.shape)]
        mesh = np.meshgrid(*axes, indexing="ij")
        return np.stack([m.ravel() for m in mesh], axis=1)

    def to_ddma(self, ids) -> np.ndarray:
        """SCOTS ids (first coordinate fastest) to ddma flat indices (C order)."""
        ids = np.asarray(ids, np.int64)
        return np.ravel_multi_index(np.unravel_index(ids, self.shape, order="F"), self.shape)

    def to_scots(self, idx) -> np.ndarray:
        """ddma flat indices (C order) to SCOTS ids."""
        idx = np.asarray(idx, np.int64)
        return np.ravel_multi_index(np.unravel_index(idx, self.shape), self.shape, order="F")

    def block(self, label: str = "") -> ScsBlock:
        """The grid as a ``UNIFORMGRID`` block."""
        return ScsBlock(
            "UNIFORMGRID",
            label=label,
            members={"DIM": self.dim},
            vectors={
                "ETA": self.eta,
                "LOWER_LEFT": self.lower_left,
                "UPPER_RIGHT": self.upper_right,
            },
        )

    @classmethod
    def from_block(cls, b: ScsBlock) -> UniformGrid:
        """Read a ``UNIFORMGRID`` block."""
        g = cls(b.vectors["ETA"], b.vectors["LOWER_LEFT"], b.vectors["UPPER_RIGHT"])
        if int(b.members.get("DIM", g.dim)) != g.dim:
            raise ValueError("SCOTS grid: DIM does not match the vectors")
        return g


def read_uniform_grid(path) -> UniformGrid:
    """Read a SCOTS ``UNIFORMGRID`` file (``write_to_file(grid, name)``)."""
    return UniformGrid.from_block(_one(read_scs(path), "UNIFORMGRID", path))


def write_uniform_grid(grid: UniformGrid, path) -> Path:
    """Write a grid as SCOTS writes it (SCOTS's ``read_from_file`` reads it back)."""
    return write_scs(path, [grid.block()])


# ---------------------------------------------------------------------- transition function
@dataclasses.dataclass
class TransitionFunction:
    """A SCOTS transition function, as stored in its files (all indices SCOTS ids).

    For target ``q`` and input ``j`` (row ``r = q * n_inputs + j``) the predecessors are
    ``pre[pre_ptr[r] : pre_ptr[r] + no_pre[r]]``; ``no_post[i * n_inputs + j]`` is the
    number of successors of ``(i, j)``, 0 for a pair without successors (out of the grid, or
    an avoided cell): SCOTS's solvers never use such a pair."""

    n_states: int
    n_inputs: int
    no_pre: np.ndarray
    no_post: np.ndarray
    pre_ptr: np.ndarray
    pre: np.ndarray

    @property
    def n_transitions(self) -> int:
        """Number of transitions (``NO_TRANS``)."""
        return int(self.pre.size)

    def check(self) -> None:
        """Raise ValueError if the arrays do not describe one transition function."""
        N, M = self.n_states, self.n_inputs
        for name in ("no_pre", "no_post", "pre_ptr"):
            if getattr(self, name).size != N * M:
                raise ValueError(f"SCOTS transition function: {name} must have N*M entries")
        if int(self.no_pre.sum()) != self.pre.size or int(self.no_post.sum()) != self.pre.size:
            raise ValueError("SCOTS transition function: counts do not add up to NO_TRANS")
        if self.pre.size and (self.pre.min() < 0 or self.pre.max() >= N):
            raise ValueError("SCOTS transition function: predecessor out of range")
        rows = self.no_pre > 0
        if np.any(self.pre_ptr[rows] + self.no_pre[rows] > self.pre.size):
            raise ValueError("SCOTS transition function: PRE_PTR out of range")

    def triples(self):
        """``(i, j, q)`` arrays of all transitions (SCOTS ids), in file order."""
        M = self.n_inputs
        rows = np.flatnonzero(self.no_pre)
        counts = self.no_pre[rows].astype(np.int64)
        starts = self.pre_ptr[rows].astype(np.int64)
        r = np.repeat(rows, counts)
        offs = np.arange(int(counts.sum()), dtype=np.int64) - np.repeat(
            np.cumsum(counts) - counts, counts
        )
        i = self.pre[np.repeat(starts, counts) + offs]
        return i.astype(np.int64), (r % M).astype(np.int64), (r // M).astype(np.int64)

    @classmethod
    def from_triples(cls, i, j, q, n_states: int, n_inputs: int) -> TransitionFunction:
        """Build from transitions ``(i, j, q)`` (SCOTS ids; duplicates are removed)."""
        i, j, q = (np.asarray(a, np.int64).ravel() for a in (i, j, q))
        M = int(n_inputs)
        key = np.unique((q * M + j) * int(n_states) + i)  # sorted by row, then predecessor
        i = key % n_states
        r = key // n_states
        no_pre = np.bincount(r, minlength=n_states * M).astype(np.int64)
        pre_ptr = np.concatenate(([0], np.cumsum(no_pre)[:-1])).astype(np.int64)
        no_post = np.bincount(i * M + r % M, minlength=n_states * M).astype(np.int64)
        return cls(int(n_states), M, no_pre, no_post, pre_ptr, i)

    def block(self) -> ScsBlock:
        """The ``TRANSITIONFUNCTION`` block."""
        return ScsBlock(
            "TRANSITIONFUNCTION",
            members={
                "NO_STATES": self.n_states,
                "NO_INPUTS": self.n_inputs,
                "NO_TRANS": self.n_transitions,
            },
            arrays={
                "NO_PRE": self.no_pre.astype(np.int64),
                "NO_POST": self.no_post.astype(np.int64),
                "PRE_PTR": self.pre_ptr.astype(np.int64),
                "PRE": self.pre.astype(np.int64),
            },
        )


def read_transition_function(path) -> TransitionFunction:
    """Read a SCOTS ``TRANSITIONFUNCTION`` file (``write_to_file(tf, name)``)."""
    b = _one(read_scs(path), "TRANSITIONFUNCTION", path)
    tf = TransitionFunction(
        int(b.members["NO_STATES"]),
        int(b.members["NO_INPUTS"]),
        *(np.asarray(b.arrays[k], np.int64) for k in ("NO_PRE", "NO_POST", "PRE_PTR", "PRE")),
    )
    if int(b.members["NO_TRANS"]) != tf.n_transitions:
        raise ValueError(f"{path}: NO_TRANS does not match PRE")
    tf.check()
    return tf


def write_transition_function(tf: TransitionFunction, path) -> Path:
    """Write a transition function as SCOTS writes it."""
    tf.check()
    return write_scs(path, [tf.block()])


# --------------------------------------------------------------------------- winning domain
@dataclasses.dataclass
class WinningDomain:
    """A SCOTS winning domain as written (SCOTS ids).

    ``states``: the winning states listed in the file; ``inputs``: per listed state the
    array of its valid inputs (all valid inputs for an invariance game, the one input of the
    memoryless reachability strategy otherwise). A reachability domain written by SCOTS does
    not list the target cells (see the module docstring)."""

    n_states: int
    n_inputs: int
    states: np.ndarray
    inputs: list

    def mask(self, grid: UniformGrid | None = None) -> np.ndarray:
        """Boolean mask of the listed states, in ddma order when ``grid`` is given."""
        m = np.zeros(self.n_states, bool)
        m[self.states if grid is None else grid.to_ddma(self.states)] = True
        return m

    def allowed(self, state_grid=None, input_order=None) -> np.ndarray:
        """``(n_states, n_inputs)`` boolean matrix of the listed state-input pairs; rows in
        ddma order when ``state_grid`` is given, columns mapped by ``input_order`` (SCOTS
        input id to ddma input index) when given."""
        A = np.zeros((self.n_states, self.n_inputs), bool)
        rows = self.states if state_grid is None else state_grid.to_ddma(self.states)
        for r, js in zip(rows, self.inputs):
            A[r, js if input_order is None else np.asarray(input_order)[js]] = True
        return A


def _wd_from_block(b: ScsBlock, path) -> WinningDomain:
    (shape, rows) = b.matrices.get("DATA", (None, None))
    if shape is None:
        raise ValueError(f"{path}: WINNINGDOMAIN without DATA")
    N, cols = shape
    states = np.array([int(r[0]) for r in rows], np.int64)
    inputs = [np.asarray(r[1:], np.int64) for r in rows]
    # with cols == 1 each row is "i j"; else "i j_0 ... j_n" (valid inputs); the input count
    # comes from the controller's input grid when known (cols is M only in the second form)
    return WinningDomain(int(N), int(cols) if cols > 1 else 0, states, inputs)


def read_winning_domain(path) -> WinningDomain:
    """Read the winning domain of a SCOTS ``WINNINGDOMAIN`` or ``STATICCONTROLLER`` file.

    The number of inputs comes from the controller's input grid, else from the matrix of an
    invariance domain; for a reachability domain without a grid it is only a lower bound
    (largest input used + 1): set ``n_inputs`` on the result when it is known."""
    blocks = read_scs(path)
    wd = _wd_from_block(_one(blocks, "WINNINGDOMAIN", path), path)
    grids = [b for b in blocks if b.type == "UNIFORMGRID" and b.label == "INPUT_SPACE"]
    if grids:
        wd.n_inputs = UniformGrid.from_block(grids[0]).size
    if wd.n_inputs == 0:
        wd.n_inputs = int(max((int(js.max()) for js in wd.inputs if js.size), default=-1)) + 1
    return wd


def read_controller(path):
    """Read a SCOTS ``STATICCONTROLLER`` file: ``(state_grid, input_grid, winning_domain)``."""
    blocks = read_scs(path)
    grids = {b.label: UniformGrid.from_block(b) for b in blocks if b.type == "UNIFORMGRID"}
    if "STATE_SPACE" not in grids or "INPUT_SPACE" not in grids:
        raise ValueError(f"{path}: a static controller needs STATE_SPACE and INPUT_SPACE grids")
    wd = _wd_from_block(_one(blocks, "WINNINGDOMAIN", path), path)
    wd.n_inputs = grids["INPUT_SPACE"].size
    return grids["STATE_SPACE"], grids["INPUT_SPACE"], wd


# ----------------------------------------------------------------- ddma import and export
def _input_order(input_grid: UniformGrid | None, n_inputs: int):
    """``(points, order)``: ddma input points (C order of the input grid) and the map from
    SCOTS input id to ddma input index (identity without a grid)."""
    if input_grid is None:
        return None, np.arange(n_inputs)
    if input_grid.size != n_inputs:
        raise ValueError("the input grid does not match the transition function's inputs")
    return input_grid.points(), input_grid.to_ddma(np.arange(n_inputs))


def outside_tool_assumption(note: str = "") -> Assumption:
    """The assumption an imported SCOTS abstraction rests on (not certified: SCOTS's
    centre successors come from the user's integrator, whose error is not bounded, and the
    growth bound is the user's)."""
    return Assumption(
        name="outside_tool_abstraction",
        statement=(
            "every successor of every state of cell q under input u lies in the cells SCOTS "
            "lists for (q, u): SCOTS's centre successor phi(tau, c, u) is exact (or its error "
            "is covered by the radius) and the radius function given to SCOTS is a growth "
            "bound (Def. VIII.2) on the cells" + (f"; {note}" if note else "")
        ),
        certified=False,
        source=SCOTS_SOURCE,
    )


def import_abstraction(
    tf: TransitionFunction,
    state_grid: UniformGrid,
    input_grid: UniformGrid | None = None,
    *,
    assumption=None,
    how: str = "abstraction computed by SCOTS",
):
    """A SCOTS transition function as a :class:`ddma.methods.symbolic.GridAbstraction`.

    States: the cells of ``state_grid`` (ddma order). Inputs: the points of ``input_grid``
    in ddma (C) order; without a grid, abstract inputs keep SCOTS's numbering and the input
    points are the indices ``0..M-1`` (enough for every solver, not for refining a
    controller). A pair is enabled when SCOTS gave it successors; its exact successor cells
    are stored (``succ_ptr``/``succ_idx``) together with their index box. The relation is
    the feedback refinement "x lies in the cell" of [reissig2017feedback] (Thm. VIII.4, as
    [rungger2016scots] Sec. 2.1 states for SCOTS's construction), resting on
    ``outside_tool_assumption`` (conditional) unless another assumption is given."""
    from ...core import Box
    from ...core.finite_model.partitions import FinitePointPartition
    from ...core.relation.relations import CellInputs, CellMembership, Relation
    from ...methods.symbolic import GridAbstraction

    tf.check()
    N, M = tf.n_states, tf.n_inputs
    if state_grid.size != N:
        raise ValueError(
            f"the state grid has {state_grid.size} points, the transition function {N} states"
        )
    points, uorder = _input_order(input_grid, M)
    Xp = state_grid.partition()
    Up = FinitePointPartition(points if points is not None else np.arange(M, dtype=float)[:, None])
    i, j, q = tf.triples()
    src = state_grid.to_ddma(i) * M + uorder[j]
    dst = state_grid.to_ddma(q)
    order = np.lexsort((dst, src))
    src, dst = src[order], dst[order]
    counts = np.bincount(src, minlength=N * M)
    succ_ptr = np.concatenate(([0], np.cumsum(counts))).astype(np.int64)
    succ_idx = dst.astype(np.int32 if N < 2**31 else np.int64)
    enabled = counts.reshape(N, M) > 0
    # SCOTS's own count per pair must agree with the predecessor lists
    no_post = np.zeros(N * M, np.int64)
    no_post[(state_grid.to_ddma(np.arange(N))[:, None] * M + uorder[None, :]).ravel()] = (
        tf.no_post.reshape(N, M).ravel()
    )
    if not np.array_equal(no_post, counts):
        raise ValueError("SCOTS transition function: NO_POST disagrees with the PRE lists")
    n = state_grid.dim
    first = np.zeros((N, M, n), np.int32)
    last = np.zeros((N, M, n), np.int32)
    if dst.size:
        multi = np.stack(np.unravel_index(dst, state_grid.shape), axis=1)
        rows = np.flatnonzero(counts)
        starts = succ_ptr[rows]
        first.reshape(N * M, n)[rows] = np.minimum.reduceat(multi, starts, axis=0)
        last.reshape(N * M, n)[rows] = np.maximum.reduceat(multi, starts, axis=0)
    relation = Relation(
        "feedback_refinement",
        "concrete",
        None,
        witness=CellMembership(Xp),
        interface=CellInputs(Up),
    )
    out = GridAbstraction(
        Xp,
        Up,
        enabled,
        first,
        last,
        None,
        None,
        relation,
        assumption if assumption is not None else outside_tool_assumption(),
        how,
        sources=(SCOTS_SOURCE, FRR_SOURCE),
        note=(
            "A pair SCOTS gave no successors is disabled, which keeps a feedback refinement "
            "(Def. V.2, Prop. VII.1) [elementary]; the overflow cells stay implicit"
        ),
    )
    out.succ_ptr, out.succ_idx = succ_ptr, succ_idx
    out.domain = Box(Xp.lo, Xp.hi)
    out.method_name = "ddma.abstraction_tools.scots"
    return out


def _rows_from_boxes(abst):
    """``(pair, cell)`` arrays (ddma flat indices, pair = q * n_p + p) of every transition
    of a grid abstraction described by index boxes (vectorised by box shape)."""
    enabled = np.asarray(abst.enabled)
    pairs = np.flatnonzero(enabled.ravel())
    f = abst.first.reshape(-1, abst.first.shape[-1])[pairs].astype(np.int64)
    la = abst.last.reshape(-1, abst.last.shape[-1])[pairs].astype(np.int64)
    sizes = la - f + 1
    shape = np.asarray(abst.X.shape)
    out_p, out_c = [], []
    uniq, inv = np.unique(sizes, axis=0, return_inverse=True)
    for k, sz in enumerate(uniq):
        sel = np.flatnonzero(inv.ravel() == k)
        offs = np.stack(np.unravel_index(np.arange(int(np.prod(sz))), sz), axis=1)  # (c, n)
        cells = f[sel][:, None, :] + offs[None, :, :]
        out_c.append(np.ravel_multi_index(tuple(np.moveaxis(cells, -1, 0)), shape).ravel())
        out_p.append(np.repeat(pairs[sel], offs.shape[0]))
    if not out_p:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate(out_p), np.concatenate(out_c)


def export_abstraction(abst, input_grid: UniformGrid | None = None):
    """A ddma grid abstraction (uniform state grid) as SCOTS records:
    ``(transition_function, state_grid, input_grid)``.

    Successors are the exact rows when stored, else the union of the parts, else the index
    boxes. Abstract inputs: when ``input_grid`` is given (or the input points are exactly
    the points of a uniform grid, which is then inferred) they are renumbered to SCOTS's
    order; otherwise they keep ddma's numbering and ``input_grid`` is None (SCOTS's solvers
    only need the numbers)."""
    state_grid = UniformGrid.from_partition(abst.X)
    N, M = abst.n_states, abst.n_inputs
    if input_grid is None:
        input_grid = _infer_grid(np.asarray(abst.U.points, float))
    if input_grid is not None:
        pts = input_grid.points()
        upts = np.asarray(abst.U.points, float).reshape(M, -1)
        if pts.shape != upts.shape or not np.allclose(
            pts, upts, rtol=0, atol=1e-12 * (1 + np.abs(pts).max())
        ):
            raise ValueError("the input points are not the points of input_grid in C order")
        to_scots_u = input_grid.to_scots(np.arange(M))
    else:
        to_scots_u = np.arange(M)
    if abst.succ_ptr is not None:
        counts = np.diff(abst.succ_ptr)
        pair = np.repeat(np.arange(N * M), counts)
        cell = np.asarray(abst.succ_idx, np.int64)
        keep = np.asarray(abst.enabled).ravel()[pair]  # pairs disabled after the rows were set
        pair, cell = pair[keep], cell[keep]
    elif abst.parts_first is not None:
        pr, ce = [], []
        for q, p in zip(*np.nonzero(abst.enabled)):
            c = abst.successor_cells(q, p)
            pr.append(np.full(c.size, q * M + p))
            ce.append(c)
        pair = np.concatenate(pr) if pr else np.zeros(0, np.int64)
        cell = np.concatenate(ce) if ce else np.zeros(0, np.int64)
    else:
        pair, cell = _rows_from_boxes(abst)
    i = state_grid.to_scots(pair // M)
    j = to_scots_u[pair % M]
    q = state_grid.to_scots(cell)
    tf = TransitionFunction.from_triples(i, j, q, N, M)
    return tf, state_grid, input_grid


def _same_points(a, b) -> bool:
    """Equal point arrays up to a relative 1e-9 (the tolerance of :func:`_infer_grid`)."""
    return a.shape == b.shape and bool(
        np.allclose(a, b, rtol=0, atol=1e-9 * (1 + np.abs(a).max(initial=0.0)))
    )


def _infer_grid(points: np.ndarray) -> UniformGrid | None:
    """The uniform grid whose points (C order) are exactly ``points``, else None."""
    if points.ndim != 2:
        return None
    axes = [np.unique(points[:, k]) for k in range(points.shape[1])]
    if int(np.prod([a.size for a in axes])) != points.shape[0]:
        return None
    eta = []
    for a in axes:
        if a.size == 1:
            eta.append(1.0)
            continue
        d = np.diff(a)
        if not np.allclose(d, d[0], rtol=1e-9, atol=0):
            return None
        eta.append(d[0])
    g = UniformGrid(np.array(eta), [a[0] for a in axes], [a[-1] for a in axes])
    return (
        g
        if np.allclose(g.points(), points, rtol=0, atol=1e-9 * (1 + np.abs(points).max()))
        else None
    )


# ----------------------------------------------------------------------- running SCOTS
def driver_path(name: str) -> Path | None:
    """Path of a compiled driver (``ddma_scots_solve``, ``ddma_scots_vehicle``,
    ``ddma_scots_abstract``): in the
    folder ``$DDMA_SCOTS_BIN`` if set, else on the PATH; None when not found."""
    if name not in DRIVERS:
        raise ValueError(f"unknown driver {name!r}; drivers: {DRIVERS}")
    folder = os.environ.get("DDMA_SCOTS_BIN")
    if folder:
        p = Path(folder) / name
        return p if p.is_file() and os.access(p, os.X_OK) else None
    found = shutil.which(name)
    return Path(found) if found else None


def _require(name: str) -> Path:
    p = driver_path(name)
    if p is None:
        raise RuntimeError(
            f"SCOTS driver {name} not found: compile it with "
            "ddma.tools.abstraction.scots.build_drivers(scots_src, out_dir) and set "
            "DDMA_SCOTS_BIN=out_dir"
        )
    return p


def build_drivers(
    scots_src, out_dir, *, compiler: str = "g++", flags=("-O3", "-std=c++14"), names=DRIVERS
) -> dict:
    """Compile ddma's drivers against SCOTS v0.2: ``scots_src`` is the SCOTS checkout
    (with ``src/scots.hh``), ``out_dir`` the folder for the binaries (use it as
    ``DDMA_SCOTS_BIN``). Returns ``{name: path}``. Needs a C++14 compiler; SCOTS's sparse
    (non-BDD) part is header only."""
    src = Path(scots_src) / "src"
    if not (src / "scots.hh").is_file():
        raise FileNotFoundError(
            f"{src / 'scots.hh'} not found: is {scots_src} a SCOTS v0.2 checkout?"
        )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    built = {}
    for name in names:
        cmd = [
            compiler,
            *flags,
            "-I",
            str(src),
            str(_CPP_DIR / f"{name}.cc"),
            "-o",
            str(out / name),
        ]
        subprocess.run(cmd, check=True)
        built[name] = out / name
    return built


@dataclasses.dataclass
class ScotsSolution:
    """Result of :func:`solve_with_scots` (ddma order).

    ``winning``: the winning cells (for a reachability game the target cells outside the
    avoid set are included, unlike SCOTS's file); ``allowed`` (n_q, n_p): the inputs SCOTS's
    strategy allows (all valid inputs for safety, the one input SCOTS picked for reach;
    none on target cells); ``domain``: SCOTS's winning domain as written; ``log``: the
    driver's output."""

    winning: np.ndarray
    allowed: np.ndarray
    domain: WinningDomain
    log: str


def solve_with_scots(
    abst, *, target=None, avoid=None, safe=None, workdir=None, timeout: float | None = None
) -> ScotsSolution:
    """Solve a reachability game (``target``, optional ``avoid``) or an invariance game
    (``safe``) on a ddma grid abstraction with SCOTS's solvers ([rungger2016scots] Sec. 2.3:
    ``solve_reachability_game``, ``solve_invariance_game`` of SCOTS v0.2), through files:
    the abstraction is written with :func:`export_abstraction`, the sets as index vectors,
    and SCOTS's winning domain read back. Masks are flat over the state cells (ddma order).
    Needs the driver ``ddma_scots_solve`` (:func:`build_drivers`)."""
    if (target is None) == (safe is None):
        raise ValueError("give either target (reachability) or safe (invariance)")
    if safe is not None and avoid is not None:
        raise ValueError("avoid is for reachability games; for safety pass safe & ~avoid")
    exe = _require("ddma_scots_solve")
    tf, state_grid, _ = export_abstraction(abst)
    N, M = tf.n_states, tf.n_inputs
    to_scots_u = _export_input_map(abst)  # the input numbering export_abstraction used

    def ids(mask):
        m = np.asarray(mask, bool).ravel()
        if m.size != N:
            raise ValueError("masks need one entry per state cell")
        return np.sort(state_grid.to_scots(np.flatnonzero(m)))

    with tempfile.TemporaryDirectory(dir=workdir) as d:
        d = Path(d)
        write_transition_function(tf, d / "tf")
        vec = {}
        if target is not None:
            game = "reach"
            vec["TARGET"] = ids(target)
            vec["AVOID"] = ids(np.zeros(N, bool) if avoid is None else avoid)
        else:
            game = "safety"
            vec["SAFE"] = ids(safe)
        write_scs(d / "spec", [ScsBlock("DDMASPEC", members={"GAME": game}, vectors=vec)])
        res = subprocess.run(
            [str(exe), str(d / "tf"), str(d / "spec"), str(d / "win")],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"ddma_scots_solve failed ({res.returncode}): {res.stderr or res.stdout}"
            )
        wd = read_winning_domain(d / "win")
    wd.n_inputs = M
    winning = wd.mask(state_grid)
    inv = np.empty(M, np.int64)
    inv[to_scots_u] = np.arange(M)  # SCOTS input id -> ddma input index
    allowed = wd.allowed(state_grid, inv)
    if target is not None:
        t = np.asarray(target, bool).ravel()
        a = np.zeros(N, bool) if avoid is None else np.asarray(avoid, bool).ravel()
        winning = winning | (t & ~a)
    return ScotsSolution(winning, allowed, wd, res.stdout)


def _export_input_map(abst) -> np.ndarray:
    """ddma input index -> SCOTS input id used by :func:`export_abstraction` (with an
    inferred input grid, else the identity)."""
    M = abst.n_inputs
    g = _infer_grid(np.asarray(abst.U.points, float))
    return g.to_scots(np.arange(M)) if g is not None else np.arange(M)


def run_vehicle(
    out_dir,
    *,
    tau: float = 0.3,
    s_lb=(0.0, 0.0, -np.pi - 0.4),
    s_ub=(10.0, 10.0, np.pi + 0.4),
    s_eta=(0.2, 0.2, 0.2),
    i_lb=(-1.0, -1.0),
    i_ub=(1.0, 1.0),
    i_eta=(0.3, 0.3),
    obstacles_as_overflow: bool = True,
    rk4_steps: int = 5,
    timeout: float | None = None,
) -> dict:
    """SCOTS's abstraction and reach-avoid controller of the vehicle (vector field and growth
    bound of [reissig2017feedback] Sec. IX-A), the path-planning example of
    [rungger2016scots] Sec. 4.1, through the driver ``ddma_scots_vehicle``. Defaults: from
    the tool paper tau = 0.3 (h * nint = 0.06 * 5 steps) and the state grid eta = 0.2 on
    [0, 10]^2 x [-pi - 0.4, pi + 0.4]; from the SCOTS v0.2 example code
    ([rungger2017scotsv02]) the inputs eta = 0.3 on [-1, 1]^2, the 15 obstacles and the
    target (the paper prints none of these; the v0.2 example itself uses 10 Runge-Kutta
    steps and theta in [-3.5, 3.5], which gives the same grid). ``rk4_steps``: classical
    Runge-Kutta steps over one period (the paper does not state the order).

    ``obstacles_as_overflow``: True passes the obstacle cells to SCOTS v0.2's
    ``compute_gb`` as avoided cells, which removes the transitions *out of* them; False builds
    the abstraction on all cells ("SCOTS #1" of Table 1). The paper's "SCOTS #2" adds the
    obstacles to the overflow symbols, which also empties every pair whose box meets an
    obstacle (Alg. 1); ``reproductions/hscc2016_rungger.py`` derives that variant from the
    imported abstraction.

    Writes ``state_grid.scs``, ``input_grid.scs``, ``tf.scs``, ``controller.scs`` and
    ``obstacles.scs`` / ``target.scs`` (index vectors, SCOTS ids) to ``out_dir`` and returns
    ``{"transitions", "winning", "t_abs", "t_syn", "log", "dir"}``."""
    exe = _require("ddma_scots_vehicle")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    args = [
        str(exe),
        str(out),
        repr(float(tau)),
        "1" if obstacles_as_overflow else "0",
        str(int(rk4_steps)),
    ]
    for v in (s_lb, s_ub, s_eta, i_lb, i_ub, i_eta):
        args += [repr(float(x)) for x in v]
    res = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
    if res.returncode != 0:
        raise RuntimeError(
            f"ddma_scots_vehicle failed ({res.returncode}): {res.stderr or res.stdout}"
        )
    info = {"log": res.stdout, "dir": out}
    for line in res.stdout.splitlines():
        key, _, val = line.partition(":")
        if key.strip() in ("transitions", "winning"):
            info[key.strip()] = int(val)
        elif key.strip() in ("t_abs", "t_syn"):
            info[key.strip()] = float(val)
    return info


# ------------------------------------------------- SCOTS's own abstraction of any system
#: vector fields the driver ``ddma_scots_abstract`` has in C++ besides the affine ones
SCOTS_FIELDS = ("affine", "vehicle")


@dataclasses.dataclass
class ScotsSystem:
    """A sampled continuous-time system as the driver ``ddma_scots_abstract`` gets it, per
    abstract input ``p`` (ddma order, the C order of the input axes):
    ``x' = F(x, u_p) + A[p] x + b[p] + v`` with ``|v| <= w`` componentwise, and the growth
    matrix ``L[p]`` of [reissig2017feedback] Thm. VIII.5 (``L_ii >= D_i f_i``,
    ``L_ij >= |D_j f_i|`` for i != j, over the states and the input point).

    ``kind``: ``"affine"`` (``F = 0``) or ``"vehicle"`` (``F`` the vehicle of
    [reissig2017feedback] Sec. IX-A, the field of ``ddma_scots_vehicle``). ``A`` (M, n, n),
    ``b`` (M, n), ``L`` (M, n, n), ``w`` (n,). SCOTS's radius is the solution of
    ``r' = L[p] r + w`` over the period from the cell's radius (Thm. VIII.5), integrated by
    the same Runge-Kutta scheme as the centre, as in SCOTS's own examples."""

    kind: str
    A: np.ndarray
    b: np.ndarray
    L: np.ndarray
    w: np.ndarray

    def __post_init__(self):
        if self.kind not in SCOTS_FIELDS:
            raise ValueError(f"kind must be one of {SCOTS_FIELDS}, got {self.kind!r}")
        A, b, L = (np.asarray(v, float) for v in (self.A, self.b, self.L))
        w = np.asarray(self.w, float).reshape(-1)
        n = w.size
        if A.ndim != 3 or A.shape[1:] != (n, n) or L.shape != A.shape or b.shape != A.shape[:2]:
            raise ValueError("A and L need shape (M, n, n) and b (M, n), n = len(w)")
        if np.any(w < 0) or not all(np.all(np.isfinite(v)) for v in (A, b, L, w)):
            raise ValueError("A, b, L, w must be finite and w >= 0")
        if self.kind == "vehicle" and (n != 3):
            raise ValueError("the vehicle has 3 states")
        object.__setattr__(self, "A", A)
        object.__setattr__(self, "b", b)
        object.__setattr__(self, "L", L)
        object.__setattr__(self, "w", w)

    @property
    def n_x(self) -> int:
        """State dimension."""
        return int(self.w.size)


def axis_grid(axes) -> UniformGrid:
    """The uniform grid whose points per axis are ``axes`` (each evenly spaced; a single
    point gets ``eta = 1``). ValueError when an axis is not evenly spaced."""
    eta, first, last = [], [], []
    for k, a in enumerate(axes):
        a = np.asarray(a, float).reshape(-1)
        if a.size == 0:
            raise ValueError(f"axis {k} has no points")
        d = np.diff(a)
        if a.size > 1 and (np.any(d <= 0) or np.ptp(d) > 1e-9 * max(1.0, np.abs(a).max())):
            raise ValueError(f"SCOTS needs evenly spaced points on each axis (axis {k})")
        eta.append(float(d.mean()) if a.size > 1 else 1.0)
        first.append(float(a[0]))
        last.append(float(a[0]) + (a.size - 1) * eta[-1])
    return UniformGrid(eta, first, last)


def rk4_period(g, y, tau: float, steps: int) -> np.ndarray:
    """Classical fixed-step Runge-Kutta of ``y' = g(y)`` over ``tau`` in ``steps`` steps,
    for rows of ``y`` (the scheme of ``ddma_scots_abstract``, in Python)."""
    y = np.array(y, float, ndmin=2)
    h = tau / steps
    for _ in range(int(steps)):
        k1 = g(y)
        k2 = g(y + h / 2 * k1)
        k3 = g(y + h / 2 * k2)
        k4 = g(y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y


def _spec_block(system: ScotsSystem, state_grid, input_grid, tau, rk4_steps, game, masks,
                pass_avoid) -> ScsBlock:  # fmt: skip
    M = input_grid.size
    if system.A.shape[0] != M:
        raise ValueError(f"the system has {system.A.shape[0]} inputs, the input grid {M}")
    to_ddma = input_grid.to_ddma(np.arange(M))  # SCOTS input id -> ddma input index
    vec = {
        "S_ETA": state_grid.eta,
        "S_NUM": np.asarray(state_grid.shape, np.int64),
        "S_OFF": state_grid.lower_left,
        "I_ETA": input_grid.eta,
        "I_NUM": np.asarray(input_grid.shape, np.int64),
        "I_OFF": input_grid.lower_left,
        "SYS_A_MAT": system.A[to_ddma].ravel(),
        "SYS_B_VEC": system.b[to_ddma].ravel(),
        "GB_L_MAT": system.L[to_ddma].ravel(),
        "GB_W_VEC": system.w,
    }
    for key, mask in masks.items():
        vec[key] = np.sort(state_grid.to_scots(np.flatnonzero(np.asarray(mask, bool).ravel())))
    members = {
        "KIND": system.kind,
        "GAME": game,
        "TAU": float(tau),
        "RK4_STEPS": int(rk4_steps),
        "DIM_X": state_grid.dim,
        "DIM_U": input_grid.dim,
        "PASS_AVOID": int(bool(pass_avoid)),
    }
    return ScsBlock("DDMASCOTS", members=members, vectors=vec)


@dataclasses.dataclass
class ScotsAbstraction:
    """Result of :func:`abstract_with_scots`: ``abstraction`` (SCOTS's transition function
    imported as a :class:`ddma.methods.symbolic.GridAbstraction`), ``winning`` (SCOTS's
    winning cells in ddma order, target cells included for a reachability game; ``None``
    without a game), ``info`` (the driver's counts and times: ``transitions``, ``winning``
    as SCOTS counts it, ``t_abs``, ``t_syn``), ``log``."""

    abstraction: object
    winning: np.ndarray | None
    info: dict
    log: str


def abstract_with_scots(
    system: ScotsSystem,
    state_grid: UniformGrid,
    input_grid: UniformGrid,
    tau: float,
    rk4_steps: int,
    *,
    target=None,
    avoid=None,
    safe=None,
    pass_avoid: bool = True,
    workdir=None,
    timeout: float | None = None,
) -> ScotsAbstraction:
    """SCOTS's own abstraction of ``system`` sampled with period ``tau`` on the cells of
    ``state_grid`` and the points of ``input_grid``, and its game, through the driver
    ``ddma_scots_abstract`` ([rungger2016scots] Alg. 1 by ``Abstraction::compute_gb``; Sec.
    2.3 by ``solve_reachability_game`` with ``target`` and ``avoid``, or
    ``solve_invariance_game`` with ``safe``; no game when all three are None).

    The centre successor is ``rk4_steps`` classical Runge-Kutta steps of the vector field,
    the radius the same scheme on ``r' = L r + w`` (as SCOTS's examples do), so the
    abstraction rests on ``outside_tool_abstraction`` (not certified: the integration error
    is not bounded). SCOTS's grid rule (points are multiples of eta) is met by running SCOTS
    in coordinates shifted by the first grid point; the cells are those of ``state_grid``.
    ``pass_avoid``: give the avoid cells to ``compute_gb`` as well (no transitions out of
    them, as SCOTS's vehicle example; the winning set is the same). Masks are flat over the
    cells in ddma order."""
    if safe is not None and (target is not None or avoid is not None):
        raise ValueError("give target (and avoid) for a reachability game or safe, not both")
    if target is None and avoid is not None:
        raise ValueError("avoid needs a target")
    if system.n_x != state_grid.dim:
        raise ValueError("the system and the state grid have different dimensions")
    exe = _require("ddma_scots_abstract")
    N = state_grid.size
    masks = {}
    if target is not None:
        game = "reach"
        masks["TARGET_IDS"] = target
        masks["AVOID_IDS"] = np.zeros(N, bool) if avoid is None else avoid
    elif safe is not None:
        game = "safety"
        masks["SAFE_IDS"] = safe
    else:
        game = "none"
    for k, v in masks.items():
        if np.asarray(v).size != N:
            raise ValueError(f"{k}: masks need one entry per state cell")
    pass_avoid = bool(pass_avoid and avoid is not None)
    spec = _spec_block(system, state_grid, input_grid, tau, rk4_steps, game, masks, pass_avoid)
    with tempfile.TemporaryDirectory(dir=workdir) as d:
        d = Path(d)
        write_scs(d / "spec", [spec])
        res = subprocess.run(
            [str(exe), "abstract", str(d / "spec"), str(d)],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"ddma_scots_abstract failed ({res.returncode}): {res.stderr or res.stdout}"
            )
        shifted = read_uniform_grid(d / "state_grid")
        if shifted.shape != state_grid.shape:
            raise RuntimeError("SCOTS built a state grid of another shape")
        tf = read_transition_function(d / "tf")
        wd = read_winning_domain(d / "win") if game != "none" else None
    abst = import_abstraction(tf, state_grid, input_grid, how="abstraction computed by SCOTS")
    winning = None
    if wd is not None:
        wd.n_inputs = tf.n_inputs
        winning = wd.mask(state_grid)
        if game == "reach":
            t = np.asarray(target, bool).ravel()
            a = masks["AVOID_IDS"]
            winning = winning | (t & ~np.asarray(a, bool).ravel())
    info = {}
    for line in res.stdout.splitlines():
        key, _, val = line.partition(":")
        key = key.strip()
        if key in ("states", "inputs", "transitions", "winning"):
            info[key] = int(val)
        elif key in ("t_abs", "t_syn"):
            info[key] = float(val)
    return ScotsAbstraction(abst, winning, info, res.stdout)


def scots_post(
    system: ScotsSystem, input_grid: UniformGrid, tau: float, rk4_steps: int, x, p, r=None,
    workdir=None,
) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """``(x_post, r_post)``: the centre successors and radii the driver
    ``ddma_scots_abstract`` computes (its ``system_post`` and ``radius_post``) for states
    ``x`` (K, n) under the abstract inputs ``p`` (K,, ddma input indices) from radii ``r``
    (default 0), to check the C++ vector field against the entry's."""
    exe = _require("ddma_scots_abstract")
    x = np.atleast_2d(np.asarray(x, float))
    p = np.asarray(p, np.int64).reshape(-1)
    r = np.zeros_like(x) if r is None else np.atleast_2d(np.asarray(r, float))
    if x.shape != r.shape or x.shape[0] != p.size or x.shape[1] != system.n_x:
        raise ValueError("x and r need shape (K, n) and p K entries")
    # any state grid does: post reads only the system and the input grid
    sg = UniformGrid(np.ones(system.n_x), np.zeros(system.n_x), np.zeros(system.n_x))
    spec = _spec_block(system, sg, input_grid, tau, rk4_steps, "none", {}, False)
    with tempfile.TemporaryDirectory(dir=workdir) as d:
        d = Path(d)
        write_scs(d / "spec", [spec])
        pts = ScsBlock(
            "DDMAPOINTS",
            vectors={"X_PTS": x.ravel(), "U_IDS": input_grid.to_scots(p), "R_PTS": r.ravel()},
        )
        write_scs(d / "points", [pts])
        res = subprocess.run(
            [str(exe), "post", str(d / "spec"), str(d / "points"), str(d / "out")],
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"ddma_scots_abstract failed ({res.returncode}): {res.stderr or res.stdout}"
            )
        out = _one(read_scs(d / "out"), "DDMAPOINTS", d / "out")
    n = system.n_x
    return out.vectors["X_POST"].reshape(-1, n), out.vectors["R_POST"].reshape(-1, n)
