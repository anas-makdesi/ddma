"""The three systems of `reed2025verification`, Sec. 5 and App. B.7, for verification through a
latent space.

- :func:`rotation_3d`: eqs. (6a)-(6b), a rotation whose angle depends on the third state, with a
  contraction by 0.7. State set :math:`[-1, 1]^3`, goal :math:`|x|_\\infty \\le 0.2`.
- :func:`rotation_observation` and :func:`rotation_6d_step`: eq. (7), the same system with three
  more states :math:`\\cos x_3, \\cos\\theta(x_3), \\sin\\theta(x_3)`.
- :class:`LidarRoom`: the robot of the 26-dimensional example: position
  :math:`s \\in \\mathbb{R}^2`, the state is 24 range readings and the vector to the
  goal, and a controller network reads this state. The source gives the step 0.4, the number
  and the range of the rays; the obstacles and the
  goal are read off its Fig. 2(c); the room, the speed and the controller are not given, so these
  are ddma's.
"""

from __future__ import annotations

import numpy as np

from ..core import Box, DiscreteTimeSystem
from ..numerics.taylor import TaylorModel, taylor_variables

__all__ = [
    "OBSTACLE",
    "ROTATION_GOAL",
    "LidarRoom",
    "rotation_3d",
    "rotation_6d_step",
    "rotation_observation",
]

SOURCE = "reed2025verification"
NO_INPUT = Box(np.zeros(0), np.zeros(0))
#: the goal set of the first two examples, in :math:`(x_1, x_2, x_3)`
ROTATION_GOAL = Box([-0.2] * 3, [0.2] * 3)
#: the obstacle of the second example, in :math:`(x_1, x_2, x_3)`
OBSTACLE = Box([0.3, -0.7, -0.25], [0.6, -0.3, 0.25])


def _angle(x3):
    return np.pi / 7 * np.cos(x3)


def rotation_3d() -> DiscreteTimeSystem:
    """:math:`x^+ = 0.7\\,(R(\\theta(x_3)) (x_1, x_2), x_3)` with
    :math:`\\theta(a) = \\tfrac{\\pi}{7} \\cos a` (eqs. (6a)-(6b)),
    on :math:`[-1, 1]^3`, without input."""

    def f(x, u, w):
        c, s = np.cos(_angle(x[:, 2])), np.sin(_angle(x[:, 2]))
        return np.stack(
            [0.7 * (x[:, 0] * c - x[:, 1] * s), 0.7 * (x[:, 0] * s + x[:, 1] * c), 0.7 * x[:, 2]],
            axis=1,
        )

    return DiscreteTimeSystem(f, Box([-1.0] * 3, [1.0] * 3), NO_INPUT, name="rotation_3d")


def rotation_observation(s):
    """The six states of eq. (7) that belong to :math:`(x_1, x_2, x_3)` (rows)."""
    a = _angle(s[:, 2])
    return np.stack([s[:, 0], s[:, 1], s[:, 2], np.cos(s[:, 2]), np.cos(a), np.sin(a)], axis=1)


def rotation_6d_step(x) -> np.ndarray:
    """Eq. (7) on rows of six states."""
    x = np.asarray(x, float)
    a = _angle(0.7 * np.arccos(np.clip(x[:, 3], -1, 1)))
    return np.column_stack(
        [
            0.7 * (x[:, 0] * x[:, 4] - x[:, 1] * x[:, 5]),
            0.7 * (x[:, 0] * x[:, 5] + x[:, 1] * x[:, 4]),
            0.7 * x[:, 2],
            np.cos(0.7 * x[:, 2]),
            np.cos(a),
            np.sin(a),
        ]
    )


class LidarRoom:
    """A robot that sees only ranges and the vector to its goal (module docstring).

    ``observe(s)``: rows of positions to rows :math:`(g - s, r_1, \\dots, r_{24})`, the state of the
    source's example divided by its scale (the room's side, the largest range).
    ``controller``: a network from this state to a velocity; :math:`s^+ = s + 0.4\\, v`.
    """

    side = 12.0
    period = 0.4
    reach = 5.0
    n_rays = 24
    obstacles = (Box([3.0, 5.0], [4.0, 10.0]), Box([5.0, 5.0], [10.0, 6.0]))
    goal = Box([9.0, 9.0], [11.0, 11.0])

    def __init__(self, controller=None):
        self.X = Box([0.0, 0.0], [self.side] * 2)
        self.target = np.array([10.0, 10.0])
        self.controller = controller
        a = 2 * np.pi * np.arange(self.n_rays) / self.n_rays
        d = np.column_stack([np.cos(a), np.sin(a)])
        self.rays = np.where(np.abs(d) < 1e-12, 0.0, d)

    def ranges(self, lo, hi) -> tuple:
        """``(r_lo, r_hi)`` (k, 24): bounds of every range reading over the boxes ``[lo, hi]`` of
        positions (rows; ``lo = hi`` gives the reading). Slab test with intervals [elementary]."""
        lo, hi = np.atleast_2d(np.asarray(lo, float)), np.atleast_2d(np.asarray(hi, float))
        k = len(lo)
        r_lo = np.full((k, self.n_rays), self.reach)
        r_hi = r_lo.copy()
        for wall in self.obstacles:
            enter = [np.zeros((k, self.n_rays)), np.zeros((k, self.n_rays))]
            leave = [np.full((k, self.n_rays), np.inf), np.full((k, self.n_rays), np.inf)]
            for i in range(2):
                d = self.rays[:, i]
                on = d != 0
                e = np.where(on, d, 1.0)
                near, far = (
                    np.where(d > 0, wall.lo[i], wall.hi[i]),
                    np.where(d > 0, wall.hi[i], wall.lo[i]),
                )
                p, q = lo[:, i, None], hi[:, i, None]
                a = np.stack([(near - p) / e, (near - q) / e])
                b = np.stack([(far - p) / e, (far - q) / e])
                # a ray parallel to the slab: always inside, never inside, or undecided
                sure = (p >= wall.lo[i]) & (q <= wall.hi[i])
                never = (q < wall.lo[i]) | (p > wall.hi[i])
                al = np.where(on, a.min(0), np.where(never, np.inf, -np.inf))
                ah = np.where(on, a.max(0), np.where(sure, -np.inf, np.inf))
                bl = np.where(on, b.min(0), np.where(sure, np.inf, -np.inf))
                bh = np.where(on, b.max(0), np.where(never, -np.inf, np.inf))
                enter = [np.maximum(enter[0], al), np.maximum(enter[1], ah)]
                leave = [np.minimum(leave[0], bl), np.minimum(leave[1], bh)]
            may = enter[0] <= leave[1]
            must = enter[1] <= leave[0]
            r_lo = np.where(may, np.minimum(r_lo, enter[0]), r_lo)
            r_hi = np.where(must, np.minimum(r_hi, enter[1]), r_hi)
        return r_lo, r_hi

    def observe(self, s) -> np.ndarray:
        """The 26 numbers the controller reads at the positions ``s`` (rows)."""
        s = np.atleast_2d(np.asarray(s, float))
        return np.hstack([(self.target - s) / self.side, self.ranges(s, s)[0] / self.reach])

    def observe_model(self, m: TaylorModel) -> TaylorModel:
        """:meth:`observe` on Taylor models of positions: the vector to the goal keeps its linear
        part, the ranges are intervals."""
        a, b = m.range()
        r_lo, r_hi = self.ranges(a, b)
        mid, rad = 0.5 * (r_lo + r_hi) / self.reach, 0.5 * (r_hi - r_lo) / self.reach
        k, d = len(mid), m.linear.shape[-1]
        return TaylorModel(
            np.hstack([(self.target - m.value) / self.side, mid]),
            np.concatenate([-m.linear / self.side, np.zeros((k, self.n_rays, d))], axis=1),
            np.hstack([-m.r_hi / self.side, -rad]),
            np.hstack([-m.r_lo / self.side, rad]),
        )

    def step(self, s) -> np.ndarray:
        """The next positions."""
        s = np.atleast_2d(np.asarray(s, float))
        return s + self.period * self.controller(self.observe(s))

    def step_model(self, lo, hi, u=None) -> TaylorModel:
        """Taylor models of the next positions on the boxes ``[lo, hi]``, from the affine bounds of
        the controller network (``linear_bounds``)."""
        m = taylor_variables(lo, hi)
        o = self.observe_model(m)
        a, b = o.range()
        B = self.controller.linear_bounds(a, b)
        A = 0.5 * (B.A_lo + B.A_hi)
        gap = 0.5 * np.abs(B.A_hi - B.A_lo).sum(-1)
        # the first two inputs are affine in the position: t_i = -tau_i there; the ranges are free
        rest = np.abs(A[:, :, 2:]).sum(-1)
        T = self.period
        c = 0.5 * (B.b_lo + B.b_hi)
        w = T * (0.5 * (B.b_hi - B.b_lo) + gap + rest) * (1 + 1e-12) + 1e-12
        return TaylorModel(m.value + T * c, m.linear - T * A[:, :, :2], -w, w)

    def system(self) -> DiscreteTimeSystem:
        """The closed loop in the position, as a system record."""
        return DiscreteTimeSystem(lambda s, u, w: self.step(s), self.X, NO_INPUT, name="lidar_room")

    def expert(self, cells: int = 120, clearance: float = 0.7, speed: float = 1.0):
        """A teacher for the controller (ddma's): from the grid of path lengths to the goal around
        the obstacles, each grown by ``clearance``, the velocity along the shortest path. Returns a
        function of positions (rows)."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra

        g = (np.arange(cells) + 0.5) * self.side / cells
        P = np.stack(np.meshgrid(g, g, indexing="ij"), -1).reshape(-1, 2)
        blocked = np.zeros(len(P), bool)
        for wall in self.obstacles:
            gap = np.maximum(np.maximum(wall.lo - P, P - wall.hi), 0.0)
            blocked |= np.sqrt((gap**2).sum(1)) < clearance
        cost = np.where(blocked, 20.0, 1.0)
        idx = np.arange(cells * cells).reshape(cells, cells)
        rows, cols, val = [], [], []
        moves = [(1, 0), (0, 1), (1, 1), (1, -1), (2, 1), (1, 2), (2, -1), (1, -2)]
        for i, j in moves:
            a = idx[: cells - i, max(0, -j) : cells - max(0, j)].ravel()
            b = a + i * cells + j
            rows.append(a)
            cols.append(b)
            val.append(np.hypot(i, j) * 0.5 * (cost[a] + cost[b]))
        G = coo_matrix((np.concatenate(val), (np.concatenate(rows), np.concatenate(cols))),
                       shape=(cells**2,) * 2)  # fmt: skip
        start = int(np.argmin(((P - self.target) ** 2).sum(1)))
        _, before = dijkstra(G.tocsr(), directed=False, indices=start, return_predecessors=True)
        ahead = np.arange(cells**2)
        for _ in range(10):
            ahead = np.where(before[ahead] >= 0, before[ahead], ahead)

        def velocity(s):
            s = np.atleast_2d(s)
            i = np.clip((s / self.side * cells).astype(int), 0, cells - 1)
            v = P[ahead[idx[i[:, 0], i[:, 1]]]] - s
            r = np.sqrt((v * v).sum(1, keepdims=True))
            return speed * v / np.maximum(r, 0.5)

        return velocity
