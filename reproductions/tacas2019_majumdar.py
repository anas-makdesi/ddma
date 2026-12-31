"""Win without blocking the others: Majumdar, Piterman, Schmuck 2019 (TACAS; arXiv:1902.05629).

The numbers of the paper, recomputed with :func:`ddma.synthesis.friendly_games.solve_gr1`:

- **Figs. 5 and 6**: every printed rank of the two small games.
- **Sec. 6, Table 1**: a robot and an obstacle in a maze, the usual strategy ("3FP", it may win by
  blocking the obstacle), the strategy that never blocks ("4FP") and the heuristic. For each we
  check on the closed loop from the first state *whether the obstacle is ever blocked*.

What the paper does not print is chosen here: the obstacle moves first in every round, a player may
wait, both use the passages in the middle column, "goals per player" are the right and left end of
the lines in turn. The counts of states depend on these choices and on how the authors' tool stores
a strategy, the times on the computer: both are shown next to the printed ones, not claimed equal.

The modified maze is played in two readings: ``jump`` (the obstacle makes up to 2 steps and may pass
over the robot, but not stop on its cell), and ``share`` (it may also stop there).

Run: ``python reproductions/tacas2019_majumdar.py`` (seconds), ``--all`` for all rows of Table 1
(minutes; the heuristic on 63/2 alone takes more than one).
"""

import sys
import time

import numpy as np

from ddma.synthesis.friendly_games import solve_gr1, turn_based_game

# (columns, lines): printed states of 3FP, 4FP, heuristic (None: no result), falsifiable / not
TABLE_1 = {
    (3, 2): ((10, 46, 12), (35, 50, 40)),
    (3, 10): ((34, 1401, 1307), (1119, 1513, 1533)),
    (3, 20): ((64, 5799, 5732), (3926, 6000, 6378)),
    (25, 2): ((94, 2144, None), (744, 2318, None)),
    (63, 2): ((397, 14259, None), (4938, 15465, None)),
}
METHODS = {"3FP": {"blocking": True}, "4FP": {}, "heuristic": {"pairs": "same"}}


def nodes(n, *members):
    return np.isin(np.arange(n), members)


def figure_5():
    """The game of Fig. 5: ``(game, assumptions, guarantees)``."""
    mine = nodes(10, 1, 3, 4, 6, 9)
    out = [[1], [8, 2], [3, 4], [2], [5], [6], [0, 7], [6], [9], [8]]
    return turn_based_game(mine, out), [nodes(10, 0, 7, 5, 4)], [nodes(10, 4)]


def figure_6():
    """The game of Fig. 6: ``(game, assumptions, guarantees)``."""
    mine = nodes(11, 1, 3, 5, 6, 8, 10)
    out = [[1], [9, 2], [3, 6], [4], [5], [0], [7], [8], [0], [10], [0]]
    A = [nodes(11, 4), nodes(11, 7, 9)]
    return turn_based_game(mine, out), A, [nodes(11, 3), nodes(11, 8, 10)]


def maze(columns, lines, variant="walk"):
    """``(game, assumptions, guarantees, start)``. A node is (robot, obstacle, whose turn)."""
    if variant not in ("walk", "jump", "share"):
        raise ValueError("variant must be walk, jump or share")
    middle, N = columns // 2, columns * lines
    near = []
    for x in range(N):
        r, c = divmod(x, columns)
        near.append(
            [x]
            + [x - 1] * (c > 0)
            + [x + 1] * (c < columns - 1)
            + [x - columns] * (c == middle and r > 0)
            + [x + columns] * (c == middle and r < lines - 1)
        )
    far = [sorted({z for y in near[x] for z in near[y]}) for x in range(N)]
    reach, share = (near if variant == "walk" else far), variant == "share"

    def node(robot, obstacle, turn):
        return 2 * (robot * N + obstacle) + turn

    out = [[] for _ in range(2 * N * N)]
    for r in range(N):
        for o in range(N):
            if r != o or share:
                out[node(r, o, 0)] = [node(r, x, 1) for x in reach[o] if x != r or share]
                out[node(r, o, 1)] = [node(x, o, 0) for x in near[r] if x != o or share]
    robot, obstacle = np.repeat(np.divmod(np.arange(N * N), N), 2, axis=1)
    right, left = np.arange(lines) * columns + columns - 1, np.arange(lines) * columns
    even = np.arange(lines) % 2 == 0
    goals, others = np.where(even, right, left), np.where(even, left, right)
    game = turn_based_game(np.arange(2 * N * N) % 2 == 1, out)
    return game, obstacle == others[:, None], robot == goals[:, None], node(columns - 1, 0, 0)


def closed_loop(s, start):
    """The nodes ``(q, a)`` of the closed loop and its edges."""
    g, number, todo, edges = s.game, {(start, 0): 0}, [(start, 0)], []
    for q, a in todo:
        w, a2 = s.choose(q, a)
        k = g.witness_move[w]
        for r in g.any_next[g.any_ptr[k] : g.any_ptr[k + 1]]:
            t = int(r), a2
            if t not in number:
                number[t] = len(todo)
                todo.append(t)
            edges.append((number[q, a], number[t]))
    return todo, np.array(edges)


def blocked(s, A, start):
    """``(states of the closed loop, how many of them block)``: a state blocks if the obstacle can't
    visit all its goals again and again from there. Read off the graph, not from the ranks."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import breadth_first_order, connected_components

    todo, e = closed_loop(s, start)
    n, q = len(todo), np.array([q for q, _ in todo])
    G = coo_matrix((np.ones(len(e)), e.T), shape=(n, n)).tocsr()
    k, part = connected_components(G, connection="strong")
    moving = np.zeros(k, bool)
    inner = part[e[:, 0]] == part[e[:, 1]]
    moving[part[e[inner, 0]]] = True
    for Ab in A:
        has = np.zeros(k, bool)
        has[part[Ab[q]]] = True
        moving &= has
    # everything that leads to a good part: search backwards from one extra node
    good = np.flatnonzero(moving[part])
    back = coo_matrix(
        (
            np.ones(len(e) + good.size),
            (np.r_[e[:, 1], np.full(good.size, n)], np.r_[e[:, 0], good]),
        ),
        shape=(n + 1, n + 1),
    ).tocsr()
    free = breadth_first_order(back, n, return_predecessors=False).size - 1
    return n, n - free


def row(columns, lines, variant, method):
    """One entry of Table 1: ``dict(states, blocked, time)``; states None if not won."""
    game, A, G, start = maze(columns, lines, variant)
    t = time.perf_counter()
    s = solve_gr1(game, A, G, **METHODS[method])
    t = time.perf_counter() - t
    if not s.winning[start]:
        return {"states": None, "blocked": None, "time": t}
    n, bad = blocked(s, A, start)
    return {"states": n, "blocked": bad, "time": t}


def main(full=False):
    for name, make in (("Fig. 5", figure_5), ("Fig. 6", figure_6)):
        game, A, G = make()
        s = solve_gr1(game, A, G)
        print(f"{name}: rank (a, i, b, j) of every node that can avoid b on the way to a")
        for a in range(len(G)):
            for b in range(len(A)):
                here = np.flatnonzero(s.steps[a, b])
                ranks = [
                    f"q{q}: ({a + 1},{s.level[a, q]},{b + 1},{s.steps[a, b, q]})" for q in here
                ]
                print("  " + "  ".join(ranks))
    print("\nTable 1: states of the closed loop (printed), * if the obstacle can get blocked")
    for size in TABLE_1 if full else ((3, 2), (3, 10), (25, 2)):
        for variant in ("walk", "jump", "share"):
            line = f"{size[0]}/{size[1]} {variant:5s}"
            for k, method in enumerate(METHODS):
                r = row(*size, variant, method)
                star = "*" if r["blocked"] else ""
                printed = TABLE_1[size][variant != "walk"][k] or "n.r."
                states = r["states"] or "n.r."
                line += f" | {method} {states}{star} ({printed}) {r['time']:.1f} s"
            print(line, flush=True)


if __name__ == "__main__":
    main("--all" in sys.argv)
