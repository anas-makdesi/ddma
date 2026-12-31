"""A8 ``lotka_volterra_2d``, ``lotka_volterra_2d_euler`` and A9 ``nonlinear_chain_10d``
(monotone embeddings paper).

Source: [makdesi2026embeddings], Section 7.

A8, Section 7.1: competitive Lotka-Volterra system. Two entries:

- ``lotka_volterra_2d``, the model as printed, with the listed self-competition terms
  :math:`a_{11} = a_{22}`:

  .. math::

      x_1(t+1) &= x_1(t)\\,(1 + r_1 (1 - a_{11} x_1(t) - a_{12} x_2(t))) + u_1(t), \\\\
      x_2(t+1) &= x_2(t)\\,(1 + r_2 (1 - a_{22} x_2(t) - a_{21} x_1(t))) + u_2(t);

- ``lotka_volterra_2d_euler``, the model the paper's code ran (confirmed by the author,
  2026-12-06; reproduction ``reproductions/ifac_embeddings_lv.py``): an Euler step of
  :math:`\\Delta t = 0.1` of the same equations,

  .. math::

      x_i(t+1) = x_i(t) + \\Delta t\\,\\big(r_i x_i(t) (1 - a_{ii} x_i(t) - a_{ij} x_j(t))
      + u_i(t)\\big).

  The printed model is this one with :math:`\\Delta t = 1`.

Both have :math:`r_1 = r_2 = 1`, :math:`a_{11} = a_{22} = 1.2`, :math:`a_{12} = a_{21} = 0.2`,
:math:`x \\in [0.5, 1.5]^2`, :math:`u \\in [-0.1, 0.1]^2`.

A9, Section 7.2: ring of :math:`N = 10` coupled units, indices modulo :math:`N`,

.. math::

    x_i(t+1) = 0.5 x_i(t) + 0.1 \\sin(x_{i-1}(t)) + 0.1 \\cos(x_{i+1}(t)) + u_i(t),

on :math:`x \\in [-2, 2]^{10}`. The input set is not stated; the author's script uses
:math:`u \\in [-0.1, 0.1]^{10}`. Two entries: ``nonlinear_chain_10d``, the ring as printed,
and ``nonlinear_chain_10d_open``, the model the script ran: an open chain with
:math:`x_0 = x_{N+1} = 0` (so :math:`x_N` gets the constant :math:`0.1 \\cos 0 = 0.1`).

All ask for a controlled invariant set in the state set. Reproduction script: A8 (Euler
entry) in ``reproductions/ifac_embeddings_lv.py``; A9 (open entry) in
``reproductions/ifac_embeddings_chain.py``.
"""

import numpy as np

from ..core.system.statespace import DiscreteTimeSystem
from ..core.system.timedomain import DiscreteTime, SampledFrom
from ._record import Benchmark, Box, Source, Specification

#: the step is one explicit Euler step taken as the system (no claim about the
#: continuous-time model, :class:`~ddma.core.SampledFrom`)
EULER_STEP = SampledFrom("approximation", "one explicit Euler step")

R1 = R2 = 1.0
A11 = A22 = 1.2
A12 = A21 = 0.2
N_CHAIN = 10
DT_LV = 0.1
U_CHAIN = 0.1  # input bound of the author's script; not printed


def lotka_volterra(x, u, w):
    """Successor of the Lotka-Volterra system with the self-competition terms a11, a22."""
    x1, x2 = x.T
    return np.stack(
        [
            x1 * (1 + R1 * (1 - A11 * x1 - A12 * x2)) + u[:, 0],
            x2 * (1 + R2 * (1 - A22 * x2 - A21 * x1)) + u[:, 1],
        ],
        axis=1,
    )


def lotka_volterra_euler(x, u, w):
    """Euler step (dt = 0.1) of the competitive Lotka-Volterra equations, as the paper's code
    ran it: :math:`x + \\Delta t\\,(r x (1 - a_{ii} x_i - a_{ij} x_j) + u)`."""
    x1, x2 = x.T
    rate = np.stack(
        [
            R1 * x1 * (1 - A11 * x1 - A12 * x2) + u[:, 0],
            R2 * x2 * (1 - A22 * x2 - A21 * x1) + u[:, 1],
        ],
        axis=1,
    )
    return x + DT_LV * rate


def chain(x, u, w):
    """Successor of the ring of Section 7.2 for batches ``x``, ``u`` of shape (K, 10)."""
    return 0.5 * x + 0.1 * np.sin(np.roll(x, 1, axis=1)) + 0.1 * np.cos(np.roll(x, -1, axis=1)) + u


def chain_open(x, u, w):
    """Successor of the open chain the paper's code ran: as :func:`chain` with
    :math:`x_0 = x_{N+1} = 0` in place of the wrap-around."""
    z = np.zeros((x.shape[0], 1))
    left = np.hstack([z, x[:, :-1]])
    right = np.hstack([x[:, 1:], z])
    return 0.5 * x + 0.1 * np.sin(left) + 0.1 * np.cos(right) + u


def benchmark_lotka_volterra() -> Benchmark:
    """A8: the competitive Lotka-Volterra example, Section 7.1."""
    X = Box([0.5, 0.5], [1.5, 1.5])
    U = Box([-0.1, -0.1], [0.1, 0.1])
    return Benchmark(
        id="lotka_volterra_2d",
        catalogue_id="A8",
        title="Competitive Lotka-Volterra system with control",
        system=DiscreteTimeSystem(
            lotka_volterra,
            X,
            U,
            state_names=("x1", "x2"),
            input_names=("u1", "u2"),
        ),
        sets={"X": X, "U": U, "X_data": X, "U_data": U},
        spec=Specification("safety", {"safe": X}, description="controlled invariant set in X"),
        tags={"bounded_derivatives", "nonlinear", "polynomial"},
        source=Source("makdesi2026embeddings", "Section 7.1, unnumbered equation"),
        setup={
            "n_data": 200,
            "derivative_bounds": {
                "dfi_dxi": [-1.9, 0.7],
                "dfi_dxj": [-0.3, -0.1],
                "dfi_dui": 1.0,
            },
            "parameters": {"r1": R1, "r2": R2, "a11": A11, "a22": A22, "a12": A12, "a21": A21},
        },
        status="partial",
        notes=(
            "The model as printed, with a11 = a22 = 1.2 as listed under it. The printed "
            "equation reads x_i (1 + r_i (1 - x_i - a_ij x_j)) and omits a_ii; the printed "
            "derivative bound df_i/dx_i in [-1.9, 0.7] holds only with a_ii "
            "(2 - 2.4 x_i - 0.2 x_j on X; [-1.3, 0.9] without).",
            "The paper's code ran an Euler step of dt = 0.1 of these equations (confirmed by "
            "the author, 2026-12-06): that model is lotka_volterra_2d_euler, which carries "
            "the reported numbers. The printed model is the same with dt = 1; on it the "
            "paper's method certifies no invariant box (reproductions/ifac_embeddings_lv.py).",
        ),
    )


def benchmark_lotka_volterra_euler() -> Benchmark:
    """A8, the model the paper's code ran: Euler step dt = 0.1, Section 7.1."""
    X = Box([0.5, 0.5], [1.5, 1.5])
    U = Box([-0.1, -0.1], [0.1, 0.1])
    return Benchmark(
        id="lotka_volterra_2d_euler",
        catalogue_id="A8",
        title="Competitive Lotka-Volterra system with control, Euler step 0.1 (as run)",
        system=DiscreteTimeSystem(
            lotka_volterra_euler,
            X,
            U,
            time=DiscreteTime(period=DT_LV, sampled_from=EULER_STEP),
            state_names=("x1", "x2"),
            input_names=("u1", "u2"),
        ),
        sets={"X": X, "U": U, "X_data": X, "U_data": U},
        spec=Specification("safety", {"safe": X}, description="controlled invariant set in X"),
        tags={"bounded_derivatives", "nonlinear", "polynomial", "euler"},
        source=Source(
            "makdesi2026embeddings",
            "Section 7.1, unnumbered equation (Euler step dt = 0.1, as the code ran it)",
            "model confirmed by the author, 2026-12-06; reproductions/ifac_embeddings_lv.py",
        ),
        setup={
            "n_data": 200,
            "dt": DT_LV,
            # exact ranges on X x U (reproductions/ifac_embeddings_lv.py, jacobian_bounds):
            # df_i/dx_i = 1 + dt (1 - 2 a_ii x_i - a_ij x_j), df_i/dx_j = -dt a_ij x_i
            "derivative_bounds": {
                "dfi_dxi": [
                    1 + DT_LV * R1 * (1 - 2 * A11 * 1.5 - A12 * 1.5),
                    1 + DT_LV * R1 * (1 - 2 * A11 * 0.5 - A12 * 0.5),
                ],
                "dfi_dxj": [-DT_LV * R1 * A12 * 1.5, -DT_LV * R1 * A12 * 0.5],
                "dfi_dui": DT_LV,
            },
            "parameters": {"r1": R1, "r2": R2, "a11": A11, "a22": A22, "a12": A12, "a21": A21},
        },
        reported={"invariant_pairs": 279, "time_s": 2.5},
        status="partial",
        notes=(
            "Partial only because dt = 0.1 is not printed: the paper prints neither dt nor "
            "a_ii in the equation, and it prints df_i/du_i = 1 and the Jacobian bounds of "
            "dt = 1; the code ran dt = 0.1 (author, 2026-12-06). The derivative bounds here "
            "are the exact ranges for dt = 0.1.",
            "The reported 279 pairs are reproduced exactly with the author's seed (42, NumPy's "
            "legacy generator, a state then an input per sample; "
            "reproductions/ifac_embeddings_lv.py, published_data); the count depends "
            "strongly on the sample.",
        ),
    )


_CHAIN_SOURCE_CODE = (
    "the author's script examples/compute_invariance_new_examples.py "
    "(Bounded_Derivatives_Invariant, read 2026-12-06)"
)


def _chain_entry(bid, title, dynamics, boundary, location, notes, reported) -> Benchmark:
    X = Box(-2.0 * np.ones(N_CHAIN), 2.0 * np.ones(N_CHAIN))
    U = Box(-U_CHAIN * np.ones(N_CHAIN), U_CHAIN * np.ones(N_CHAIN))
    return Benchmark(
        id=bid,
        catalogue_id="A9",
        title=title,
        system=DiscreteTimeSystem(
            dynamics,
            X,
            U,
            state_names=tuple(f"x{i}" for i in range(1, N_CHAIN + 1)),
            input_names=tuple(f"u{i}" for i in range(1, N_CHAIN + 1)),
        ),
        sets={"X": X, "U": U, "X_data": X, "U_data": U},
        spec=Specification("safety", {"safe": X}, description="controlled invariant set in X"),
        tags={"bounded_derivatives", "nonlinear", "scalable"},
        source=Source("makdesi2026embeddings", location, f"input set from {_CHAIN_SOURCE_CODE}"),
        setup={
            "n_data": 1000,
            "N": N_CHAIN,
            "boundary": boundary,
            "derivative_bounds": {
                "dfi_dxi": 0.5,
                "dfi_dxim1": [-0.1, 0.1],
                "dfi_dxip1": [-0.1, 0.1],
                "dfi_dui": 1.0,
            },
        },
        reported=reported,
        status="partial",
        notes=notes,
    )


def benchmark_chain() -> Benchmark:
    """A9: the ten-unit nonlinear ring as printed, Section 7.2."""
    return _chain_entry(
        "nonlinear_chain_10d",
        "Ring of ten coupled nonlinear units",
        chain,
        "ring",
        "Section 7.2, unnumbered equation",
        (
            "The model as printed (indices modulo N, a ring). The paper's code ran an open "
            "chain with zero boundary values instead: that model is "
            "nonlinear_chain_10d_open, which carries the reported numbers.",
            "The input set U = [-0.1, 0.1]^10 is not stated in the paper; it is the one of "
            "the author's script (input_bounds), read 2026-12-06.",
        ),
        {},
    )


def benchmark_chain_open() -> Benchmark:
    """A9, the model the paper's code ran: an open chain with zero boundary values."""
    return _chain_entry(
        "nonlinear_chain_10d_open",
        "Open chain of ten coupled nonlinear units (as run)",
        chain_open,
        "open",
        "Section 7.2, unnumbered equation (open chain, as the code ran it)",
        (
            "The paper prints a ring (indices modulo N). The author's script uses "
            "x_0 = x_{N+1} = 0 instead: x_1 gets 0.1 sin(0) = 0 from the left and x_N the "
            "constant 0.1 cos(0) = 0.1 from the right; its Jacobian bounds have no "
            "wrap-around entries. The published figure and time come from this model.",
            "Not printed, from the script: U = [-0.1, 0.1]^10; 1000 data points with x "
            "uniform on X and u uniform on U (seed 42); derivative bounds from the model, not "
            "estimated.",
        ),
        {"time_s_below": 60.0},
    )
