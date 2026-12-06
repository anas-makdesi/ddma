"""Transition data (roadmap M1.4): one record for the data every method learns from.

A :class:`TransitionData` holds transitions :math:`(x_i, u_i, x_i^+)`, :math:`i = 1, \\dots, N`,
of a discrete-time system, and optionally the measured outputs of the states and of the
successors. Today's arrays are derived from it: ``(X, U, Xnext)`` by :meth:`arrays` and the
regression data ``(Z, Y)`` of :func:`ddma.transitions_to_data` by :meth:`regression`, whose rows
are :math:`z_i = (x_i, u_i)` and the data target :math:`r_i = x_i^+ - g(x_i, u_i)` (the symbol
:math:`y` is kept for outputs, Concepts page "Notation"). Every
function of ddma still accepts plain arrays; the record is what new methods and the M1.5
system classes produce and consume.

Measured outputs: states, when present, are exact. ``outputs`` and ``successor_outputs`` are
measurements of the outputs :math:`H(x)` of the states and of the successors, corrupted by the
measurement noise :math:`v`; :math:`H` and :math:`v` are described by the system
(``System.output`` and ``System.measurement_noise``), not by the data. The additive form
:math:`y = H(x) + v` used in the tests is an example, not a requirement (new, no source).
A record may hold measured outputs only (no states): no method of ddma learns from such data
yet (roadmap M4), so :meth:`arrays` and :meth:`regression` refuse it instead of handing out
outputs as states.
The record design is new (no source); the regression data :math:`(z_i, r_i)` are the data
:math:`D'` of TAC 2024, Sec. III, and thesis Sec. 4.4 (written there :math:`(x_k, u_k, y_k)`).
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from .._deprecation import renamed_keywords

__all__ = ["TransitionData", "as_transition_arrays"]


def _matrix(a, name: str) -> Optional[np.ndarray]:
    """A read-only float copy of ``a`` as an (N, d) array; a 1-D array is N scalars."""
    if a is None:
        return None
    m = np.asarray(a, dtype=float)
    if m.ndim == 0:
        m = m.reshape(1, 1)
    elif m.ndim == 1:
        m = m.reshape(-1, 1)
    if m.ndim != 2:
        raise ValueError(f"{name} must be an (N, d) array, got shape {m.shape}")
    if not np.all(np.isfinite(m)):
        raise ValueError(f"{name} must be finite")
    m = m.copy()
    m.setflags(write=False)
    return m


class TransitionData:
    """Transitions :math:`(x_i, u_i, x_i^+)` with optional measured outputs (roadmap M1.4).

    Parameters
    ----------
    states : (N, n_x) array of exact states :math:`x_i`, or None for output-only data.
    inputs : (N, n_u) array of inputs :math:`u_i` (``n_u`` may be 0).
    successors : (N, n_x) array of exact successors :math:`x_i^+`; given exactly when
        ``states`` is. When ``n_x = 0`` (a static map) it holds the map's values, of any
        width.
    outputs : optional (N, n_y) array of measured outputs of the states.
    successor_outputs : optional (N, n_y) array of measured outputs of the successors.

    A 1-D array is read as N scalars (one column), unlike the plain-array functions, which
    read a 1-D array as one row. ``n_x`` may be 0 (a static map: ``inputs`` holds its
    argument and ``successors`` its values, of any width, as in
    :meth:`ddma.benchmarks.Benchmark.sample_data`). Output-only data (no states) needs both
    ``outputs`` and ``successor_outputs``. The arrays are read-only copies. Two records are
    equal when all their arrays are equal.
    """

    __slots__ = ("states", "inputs", "successors", "outputs", "successor_outputs")

    def __init__(
        self,
        states=None,
        inputs=None,
        successors=None,
        *,
        outputs=None,
        successor_outputs=None,
    ):
        if inputs is None:
            raise ValueError("inputs are required (an (N, 0) array when there are none)")
        u = _matrix(inputs, "inputs")
        n = u.shape[0]
        x = _matrix(states, "states")
        xn = _matrix(successors, "successors")
        y = _matrix(outputs, "outputs")
        yn = _matrix(successor_outputs, "successor_outputs")
        if (x is None) != (xn is None):
            raise ValueError("give both states and successors, or neither (output-only data)")
        if x is None and (y is None or yn is None):
            raise ValueError("output-only data needs both outputs and successor_outputs")
        for name, a in (
            ("states", x),
            ("successors", xn),
            ("outputs", y),
            ("successor_outputs", yn),
        ):
            if a is not None and a.shape[0] != n:
                raise ValueError(f"{name} has {a.shape[0]} rows but inputs have {n}")
        if x is not None and x.shape[1] != xn.shape[1] and x.shape[1] != 0:
            raise ValueError(f"states have {x.shape[1]} columns but successors {xn.shape[1]}")
        if y is not None and yn is not None and y.shape[1] != yn.shape[1]:
            raise ValueError(
                f"outputs have {y.shape[1]} columns but successor_outputs {yn.shape[1]}"
            )
        for name, a in (
            ("states", x),
            ("inputs", u),
            ("successors", xn),
            ("outputs", y),
            ("successor_outputs", yn),
        ):
            object.__setattr__(self, name, a)

    def __setattr__(self, name, value):
        raise AttributeError("TransitionData is immutable")

    def __reduce__(self):
        return (
            _rebuild,
            (self.states, self.inputs, self.successors, self.outputs, self.successor_outputs),
        )

    # ------------------------------------------------------------------ sizes
    def __len__(self) -> int:
        return int(self.inputs.shape[0])

    @property
    def n(self) -> int:
        """Number N of transitions."""
        return len(self)

    @property
    def n_x(self) -> Optional[int]:
        """State dimension, or None for output-only data."""
        return None if self.states is None else int(self.states.shape[1])

    @property
    def n_u(self) -> int:
        """Input dimension."""
        return int(self.inputs.shape[1])

    @property
    def n_y(self) -> Optional[int]:
        """Output dimension, or None when no output is measured."""
        for a in (self.outputs, self.successor_outputs):
            if a is not None:
                return int(a.shape[1])
        return None

    @property
    def has_states(self) -> bool:
        """Whether exact states and successors are known (False for output-only data)."""
        return self.states is not None

    @property
    def has_outputs(self) -> bool:
        """Whether any measured output is stored."""
        return self.outputs is not None or self.successor_outputs is not None

    # ------------------------------------------------------------------ derived arrays
    def _need_states(self):
        if self.states is None:
            raise ValueError(
                "these transitions hold measured outputs only (no exact states); no ddma "
                "method learns from output-only data yet (roadmap M4)"
            )

    def arrays(self):
        """``(X, U, Xnext)``: the arrays every function of ddma accepts (writable copies).

        Raises ValueError for output-only data.
        """
        self._need_states()
        return self.states.copy(), self.inputs.copy(), self.successors.copy()

    def regression(self, g: Optional[Callable] = None):
        """``(Z, Y)`` with rows :math:`z_i = (x_i, u_i)` and :math:`r_i = x_i^+ - g(x_i, u_i)`.

        Equal to ``ddma.transitions_to_data(*self.arrays(), g)``; ``g`` (vectorized,
        ``(X, U) -> (N, n_x)``) is the known part, None for g = 0. Raises ValueError for
        output-only data.
        """
        X, U, Xn = self.arrays()
        Y = Xn if g is None else Xn - _known_part(g, X, U, Xn.shape)
        return np.hstack([X, U]), Y

    @classmethod
    @renamed_keywords(Y="R")
    def from_regression(cls, Z, R, n_x: int, g: Optional[Callable] = None) -> TransitionData:
        """Transitions from regression data ``(Z, R)``: inverse of :meth:`regression`.

        The first ``n_x`` columns of ``Z`` are the states (``n_x = 0`` for a static map), the
        rest the inputs, and the successors are :math:`R + g(X, U)` (``R`` when ``g`` is
        None). With a ``g`` the round trip is exact up to the rounding of
        :math:`(x^+ - g) + g`.
        """
        Z = np.asarray(Z, dtype=float)
        Z = Z.reshape(-1, 1) if Z.ndim == 1 else np.atleast_2d(Z)
        R = np.asarray(R, dtype=float)
        if R.ndim == 1:
            R = R[:, None]
        if not 0 <= n_x <= Z.shape[1]:
            raise ValueError(f"n_x must be between 0 and {Z.shape[1]}, got {n_x}")
        if n_x and R.shape[1] != n_x:
            raise ValueError(f"R has {R.shape[1]} columns but n_x = {n_x}")
        X, U = Z[:, :n_x], Z[:, n_x:]
        Xn = R if g is None else R + _known_part(g, X, U, R.shape)
        return cls(X, U, Xn)

    # ------------------------------------------------------------------ combining
    def select(self, idx) -> TransitionData:
        """The transitions with indices (or boolean mask) ``idx``, in that order."""
        idx = np.asarray(idx)
        if idx.dtype == bool:
            if idx.shape != (len(self),):
                raise ValueError(f"a mask needs {len(self)} entries")
        else:
            idx = np.atleast_1d(idx)
            if idx.size == 0:
                idx = idx.astype(int)
            if idx.ndim != 1:
                raise ValueError("idx must be a 1-D array of indices or a boolean mask")

        def pick(a):
            return None if a is None else a[idx]

        return TransitionData(
            pick(self.states),
            pick(self.inputs),
            pick(self.successors),
            outputs=pick(self.outputs),
            successor_outputs=pick(self.successor_outputs),
        )

    @classmethod
    def concatenate(cls, *parts: TransitionData) -> TransitionData:
        """All transitions of ``parts`` in order. Every part must hold the same fields."""
        if not parts:
            raise ValueError("give at least one TransitionData")
        fields = ("states", "inputs", "successors", "outputs", "successor_outputs")
        out = {}
        for f in fields:
            arrays = [getattr(p, f) for p in parts]
            if any(a is None for a in arrays) and not all(a is None for a in arrays):
                raise ValueError(f"{f} is stored in some parts but not in others")
            out[f] = None if arrays[0] is None else np.vstack(arrays)
        return cls(
            out["states"],
            out["inputs"],
            out["successors"],
            outputs=out["outputs"],
            successor_outputs=out["successor_outputs"],
        )

    # ------------------------------------------------------------------ records
    def to_dict(self) -> dict:
        """Plain fields (lists of rows, None for absent fields), as the MATLAB struct of
        ``ddma.transition_data`` holds them (absent fields there are empty)."""

        def rows(a):
            return None if a is None else a.tolist()

        return {
            "type": "transition_data",
            "n": len(self),
            "n_x": self.n_x,
            "n_u": self.n_u,
            "n_y": self.n_y,
            "states": rows(self.states),
            "inputs": rows(self.inputs),
            "successors": rows(self.successors),
            "outputs": rows(self.outputs),
            "successor_outputs": rows(self.successor_outputs),
        }

    @classmethod
    def from_dict(cls, d: dict) -> TransitionData:
        """Inverse of :meth:`to_dict`."""
        n_u = int(d.get("n_u", 0))
        n = int(d["n"])

        def arr(key, width=None):
            v = d.get(key)
            if v is None:
                return None
            a = np.asarray(v, dtype=float)
            if n == 0:
                return a.reshape(0, int(width or 0))
            return a.reshape(n, 0) if a.size == 0 else a.reshape(n, -1)

        return cls(
            arr("states", d.get("n_x")),
            arr("inputs", n_u),
            arr("successors", d.get("n_x")),
            outputs=arr("outputs", d.get("n_y")),
            successor_outputs=arr("successor_outputs", d.get("n_y")),
        )

    def __eq__(self, other) -> bool:
        if not isinstance(other, TransitionData):
            return NotImplemented
        for f in self.__slots__:
            a, b = getattr(self, f), getattr(other, f)
            if (a is None) != (b is None):
                return False
            if a is not None and (a.shape != b.shape or not np.array_equal(a, b)):
                return False
        return True

    __hash__ = None

    def __repr__(self) -> str:
        kind = "exact states" if self.has_states else "outputs only"
        y = f", n_y={self.n_y}" if self.has_outputs else ""
        return f"TransitionData(N={len(self)}, n_x={self.n_x}, n_u={self.n_u}{y}, {kind})"


def _rebuild(states, inputs, successors, outputs, successor_outputs):
    return TransitionData(
        states, inputs, successors, outputs=outputs, successor_outputs=successor_outputs
    )


def as_transition_arrays(X, U=None, Xnext=None):
    """``(X, U, Xnext)`` from a :class:`TransitionData` or from the three arrays themselves.

    The entry point of functions that take transitions: pass either a record as ``X`` (and
    nothing for ``U``, ``Xnext``) or three arrays, which are returned unchanged.
    """
    if isinstance(X, TransitionData):
        if U is not None or Xnext is not None:
            raise ValueError("pass a TransitionData alone, without U and Xnext")
        return X.arrays()
    if U is None or Xnext is None:
        raise ValueError("pass X, U and Xnext, or a TransitionData")
    return X, U, Xnext


def _known_part(g: Callable, X, U, shape) -> np.ndarray:
    """``g(X, U)`` as an array of ``shape`` (N, n_x).

    Accepted: an (N, n_x) array; a 1-D array of length N when n_x = 1 (read as one column);
    a constant, given as a scalar, a (1, n_x) row, or a 1-D array of length n_x (broadcast
    over the rows; a 1-D array of length n_x > 1 is refused when N = n_x, because it could
    also be one value per sample). Any other shape raises ``ValueError`` instead of
    broadcasting: an (N,) array minus an (N, 1) array would silently give an (N, N) target
    (M1 review, C4).
    """
    N, n = shape
    G = np.asarray(g(X, U), dtype=float)
    if G.ndim == 1 and n == 1 and G.shape[0] == N:
        G = G[:, None]
    elif (
        G.ndim == 0 or G.shape == (1, n) or (G.ndim == 1 and G.shape[0] == n and (n == 1 or N != n))
    ):
        G = np.broadcast_to(G.reshape(1, -1) if G.ndim else G, shape)
    if G.shape != (N, n):
        raise ValueError(f"the known part g(X, U) has shape {G.shape}, expected {(N, n)}")
    return G
