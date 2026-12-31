"""Parity games in the PGSolver format, and the outside solver Oink.

A ddma game (:class:`ddma.synthesis.games.Arena` with coloured edges and an Emerson-Lei condition)
is a *parity* game when the Zielonka tree of its condition is a chain (every node has at most one
child): parity, Büchi, co-Büchi and one-pair Rabin or Streett conditions are of this kind
(`zielonka1998`; `dziembowski1997memory`, Def. 2). :func:`parity_priorities` turns a colour
set into a priority, :func:`to_parity_game` writes the game with priorities on vertices (an
edge with colours gets its own middle vertex), and :func:`write_pgsolver` /
:func:`read_solution` handle the text format of PGSolver (`friedmann2009pgsolver`) that
Oink (`vandijk2018oink`) reads and writes. :func:`solve_with_oink` runs Oink out of process
(the binary is found through the environment variable ``DDMA_OINK_BIN`` or on ``PATH``);
ddma ships no Oink code. Used by ``benchmarks/games.py`` to compare ddma's own solver with
Oink's solvers.

**Priority of a colour set** (max-parity, player 0 = "even"): let
:math:`C_0 \\supset C_1 \\supset \\dots \\supset C_k` be the chain of the Zielonka tree. The
winner of a play whose colours seen infinitely often form the set :math:`M` is the winner of
the deepest node :math:`C_d` with :math:`M \\subseteq C_d` (the definition of the tree:
the children of a node are the maximal subsets with the other winner, and a chain has one
child per node). Giving an edge with colour set :math:`m` the priority
:math:`b - d(m)`, :math:`d(m) = \\max\\{i : m \\subseteq C_i\\}`, the largest priority seen
infinitely often is :math:`b - d(M)` because :math:`d` of a union is the minimum of the
:math:`d` of its parts (the :math:`C_i` are nested), and winners alternate along the chain,
so choosing the parity of :math:`b` to match the root makes "largest priority even" the
same as "player 0 wins" [elementary].
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ...core.goal.automata import Acceptance
from ...synthesis.games import Arena, zielonka_tree

__all__ = [
    "OinkResult",
    "ParityGame",
    "parity_priorities",
    "random_parity_game",
    "read_solution",
    "solve_with_oink",
    "to_parity_game",
    "write_pgsolver",
]


@dataclass
class ParityGame:
    """A max-parity game with priorities on vertices. ``owner`` (n,) 0/1 (0 = even, the
    controller), ``priority`` (n,) int, successors in CSR form: those of v are
    ``succ[ptr[v]:ptr[v+1]]``; every vertex has at least one successor. ``n_orig``: the first
    ``n_orig`` vertices are the vertices of the arena it was made from."""

    owner: np.ndarray
    priority: np.ndarray
    ptr: np.ndarray
    succ: np.ndarray
    n_orig: int

    @property
    def n_vertices(self) -> int:
        """Number of vertices."""
        return int(self.owner.size)

    @property
    def n_edges(self) -> int:
        """Number of edges."""
        return int(self.succ.size)


def parity_priorities(acc: Acceptance, colours: int | None = None):
    """``(prio, base)``: ``prio(mask)`` gives the max-parity priority of an edge whose colour
    set is the bit mask ``mask`` (see the module docstring). Raises ``ValueError`` when the
    condition is not a parity condition (its Zielonka tree is not a chain)."""
    node = zielonka_tree(acc, colours)
    chain = []
    while True:
        chain.append(node)
        if not node.children:
            break
        if len(node.children) > 1:
            raise ValueError("not a parity condition: the Zielonka tree branches")
        node = node.children[0]
    k = len(chain) - 1
    # depth 0 gets priority b; parity of b matches the root's winner (even <=> player 0)
    b = k + 1 if (k + 1) % 2 == chain[0].winner else k + 2
    sets = [c.colours for c in chain]

    def prio(mask: int) -> int:
        d = 0
        for i, c in enumerate(sets):
            if mask & ~c == 0:
                d = i
            else:
                break
        return b - d

    return prio, b


def to_parity_game(arena: Arena, acc: Acceptance) -> ParityGame:
    """The parity game of ``arena`` with the parity-type condition ``acc``. Original
    vertices keep their numbers and get the priority of the empty colour set; every edge
    whose colour set has a higher priority goes through a new middle vertex (owned by
    player 0, one successor) carrying that priority; a vertex without edges gets an edge to
    a sink that its owner loses (a self-loop with the largest priority of the other
    player's parity). The winning regions on the original vertices are those of the arena."""
    used = 0
    for i in acc.sets():
        used |= 1 << i
    prio, b = parity_priorities(acc, used)
    cols = (arena.colours & np.uint64(used)).astype(np.int64)
    uniq, inv = np.unique(cols, return_inverse=True)
    pr_e = np.array([prio(int(m)) for m in uniq], np.int64)[inv]
    p0 = prio(0)
    n = arena.n_vertices
    mid = pr_e != p0
    n_mid = int(mid.sum())
    top = max(b, p0) + 2
    sink_lose = {0: n + n_mid, 1: n + n_mid + 1}  # sink that player p loses
    sink_prio = {0: top if top % 2 == 1 else top + 1, 1: top if top % 2 == 0 else top + 1}
    n_all = n + n_mid + 2
    owner = np.zeros(n_all, np.int8)
    owner[:n] = arena.owner
    owner[sink_lose[1]] = 1
    priority = np.full(n_all, p0, np.int64)
    priority[n : n + n_mid] = pr_e[mid]
    priority[sink_lose[0]] = sink_prio[0]
    priority[sink_lose[1]] = sink_prio[1]
    mid_id = np.full(arena.n_edges, -1, np.int64)
    mid_id[mid] = n + np.arange(n_mid)
    first_hop = np.where(mid, mid_id, arena.dst)
    src = np.concatenate([arena.src, mid_id[mid], [sink_lose[0], sink_lose[1]]])
    dst = np.concatenate([first_hop, arena.dst[mid], [sink_lose[0], sink_lose[1]]])
    deg = np.bincount(arena.src, minlength=n)
    dead = np.flatnonzero(deg == 0)
    src = np.concatenate([src, dead])
    dst = np.concatenate([dst, np.where(arena.owner[dead] == 0, sink_lose[0], sink_lose[1])])
    order = np.argsort(src, kind="stable")
    ptr = np.zeros(n_all + 1, np.int64)
    np.add.at(ptr, src + 1, 1)
    return ParityGame(owner, priority, np.cumsum(ptr), dst[order].astype(np.int64), n)


def random_parity_game(n: int, n_prio: int, deg: tuple[int, int] = (2, 5), seed: int = 0):
    """A random max-parity game in the style of PGSolver's ``randomgame``
    (`friedmann2009pgsolver`): ``n`` vertices, priorities uniform in ``0..n_prio-1``,
    owners uniform, out-degree uniform in ``deg`` (inclusive), successors uniform (repeats
    removed; ``deg[0] >= 1``, so every vertex has a successor). ``n_prio`` at most 20 (the
    limit of :func:`ddma.synthesis.games.zielonka_tree`). Returns ``(ParityGame, Arena,
    Acceptance)``:
    the arena puts the colour of the source's priority on every out-edge, with the HOA
    condition "parity max even"."""
    from ...core.goal.automata import _parity_condition

    if deg[0] < 1 or deg[1] < deg[0]:
        raise ValueError("deg must satisfy 1 <= deg[0] <= deg[1]")
    if not 1 <= n_prio <= 20:
        raise ValueError("n_prio must be between 1 and 20")
    rng = np.random.default_rng(seed)
    owner = rng.integers(0, 2, n).astype(np.int8)
    priority = rng.integers(0, n_prio, n).astype(np.int64)
    d = rng.integers(deg[0], deg[1] + 1, n)
    src = np.repeat(np.arange(n), d)
    dst = rng.integers(0, n, src.size)
    key = np.unique(src * n + dst)
    src, dst = key // n, key % n
    ptr = np.zeros(n + 1, np.int64)
    np.add.at(ptr, src + 1, 1)
    pg = ParityGame(owner, priority, np.cumsum(ptr), dst, n)
    colours = (np.uint64(1) << priority[src].astype(np.uint64)).astype(np.uint64)
    arena = Arena(owner, src, dst, colours)
    return pg, arena, _parity_condition("parity max even", n_prio)


def write_pgsolver(game: ParityGame, path) -> Path:
    """Write ``game`` in the PGSolver text format: ``parity <max id>;`` then one line
    ``<id> <priority> <owner> <succ>,<succ>,...;`` per vertex (`friedmann2009pgsolver`)."""
    path = Path(path)
    succ = game.succ.astype(str)
    ptr = game.ptr
    with open(path, "w") as f:
        f.write(f"parity {game.n_vertices - 1};\n")
        lines = []
        for v in range(game.n_vertices):
            lines.append(
                f"{v} {game.priority[v]} {game.owner[v]} {','.join(succ[ptr[v] : ptr[v + 1]])};"
            )
            if len(lines) >= 100_000:
                f.write("\n".join(lines) + "\n")
                lines = []
        if lines:
            f.write("\n".join(lines) + "\n")
    return path


def read_solution(path, n: int) -> np.ndarray:
    """Winner per vertex (``-1`` when not listed) from a PGSolver solution file
    (``paritysol <n>;`` then ``<id> <winner> [<strategy>];`` per line)."""
    win = np.full(n, -1, np.int8)
    for line in Path(path).read_text().splitlines():
        line = line.strip().rstrip(";")
        if not line or line.startswith("paritysol"):
            continue
        parts = line.split()
        v, w = int(parts[0]), int(parts[1])
        if v < n:
            win[v] = w
    return win


@dataclass
class OinkResult:
    """Result of :func:`solve_with_oink`. ``win0``: vertices of the original arena won by
    player 0; ``solve_seconds``: Oink's own "total solving time" (preprocessing and solving,
    no parsing); ``wall_seconds``: the whole run (parsing included); ``log``: Oink's output."""

    win0: np.ndarray
    solve_seconds: float | None
    wall_seconds: float
    log: str


def oink_binary() -> str | None:
    """Path of the ``oink`` binary (``DDMA_OINK_BIN``, else ``PATH``), or None."""
    b = os.environ.get("DDMA_OINK_BIN")
    if b:
        p = Path(b)
        p = p / "oink" if p.is_dir() else p
        return str(p) if p.exists() else None
    return shutil.which("oink")


def solve_with_oink(
    game: ParityGame,
    solver: str = "zlk",
    *,
    workers: int | None = None,
    timeout: float | None = None,
    extra: tuple[str, ...] = (),
    workdir=None,
) -> OinkResult:
    """Solve ``game`` with Oink's solver ``solver`` (e.g. ``zlk`` Zielonka, ``tl`` tangle
    learning, ``fpi`` fixpoint iteration, ``npp`` priority promotion; `vandijk2018oink`).
    ``workers``: Oink's ``-w`` (parallel solvers only)."""
    exe = oink_binary()
    if exe is None:
        raise RuntimeError("oink not found: set DDMA_OINK_BIN or put oink on PATH")
    with tempfile.TemporaryDirectory(dir=workdir) as d:
        g = write_pgsolver(game, Path(d) / "game.pg")
        sol = Path(d) / "game.sol"
        cmd = [exe, f"--{solver}", "-i", str(g), "-o", str(sol), *extra]
        if workers is not None:
            cmd += ["-w", str(workers)]
        t0 = time.perf_counter()
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        wall = time.perf_counter() - t0
        if res.returncode != 0:
            raise RuntimeError(f"oink failed ({res.returncode}): {res.stderr or res.stdout}")
        win = read_solution(sol, game.n_vertices)
    if (win[: game.n_orig] < 0).any():
        raise RuntimeError("Oink's solution leaves vertices of the game undecided")
    m = re.search(r"total solving time:\s*([0-9.eE+-]+)", res.stdout)
    return OinkResult(win[: game.n_orig] == 0, float(m.group(1)) if m else None, wall, res.stdout)
