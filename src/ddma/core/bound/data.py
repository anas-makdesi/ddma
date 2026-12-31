"""Transition data (roadmap M1.4): one record for the data every method learns from.

A :class:`TransitionData` holds transitions :math:`(x_i, u_i, x_i^+)`, :math:`i = 1, \\dots, N`,
of a discrete-time system, and optionally the measured outputs of the states and of the
successors. Today's arrays are derived from it: ``(X, U, Xnext)`` by :meth:`arrays` and the
regression data ``(Z, Y)`` of :func:`ddma.transitions_to_data` by :meth:`regression`, whose rows
are :math:`z_i = (x_i, u_i)` and the data target :math:`r_i = x_i^+ - g(x_i, u_i)` (the symbol
:math:`y` is kept for outputs, Concepts page "Notation"). Every
function of ddma still accepts plain arrays; the record is what new methods and the M1.5
system classes produce and consume.

Readings: states and successors are exact unless the sampling record says that they were read
by a sensor with an error (``Sampling.measured`` names ``"states"`` and ``"successors"``); then
they are the readings :math:`\\hat x = x + v`, :meth:`arrays` and :meth:`regression` refuse them,
and a method that accounts for the error takes :meth:`readings` and
:attr:`TransitionData.reading_error`.
Measured outputs: ``outputs`` and ``successor_outputs`` are
measurements of the outputs :math:`H(x)` of the states and of the successors, corrupted by the
measurement noise :math:`v`; :math:`H` and :math:`v` are described by the system
(``System.output`` and ``System.measurement_noise``), not by the data. The additive form
:math:`y = H(x) + v` used in the tests is an example, not a requirement (new, no source).
A record may hold measured outputs only (no states): no method of ddma learns from such data
yet (roadmap M4), so :meth:`arrays` and :meth:`regression` refuse it instead of handing out
outputs as states.
How the transitions were drawn is the :class:`~ddma.core.Sampling` record (core change 9,
:mod:`ddma.core.bound.sampling`): i.i.d. points, runs of the system, points per cell, chosen points,
or unknown. Trajectory data carry a run and a step index per row, incremental updates a batch
index (:meth:`TransitionData.extend`), sampled continuous-time data optional time stamps, and
:meth:`TransitionData.transform` moves the data to new coordinates with the forward map only.
The record design is new (no source); the regression data :math:`(z_i, r_i)` are the data
:math:`D'` of TAC 2024, Sec. III, and thesis Sec. 4.4 (written there :math:`(x_k, u_k, y_k)`).
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from ..._deprecation import renamed_keywords

__all__ = ["TransitionData", "as_transition_arrays"]

_INDEX_FIELDS = ("run", "step", "batch")


def _plain_sampling() -> dict:
    """The plain form of ``Sampling()``: data with this record store no sampling key."""
    from .sampling import Sampling

    return Sampling().to_dict()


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


def _index(a, name: str, n: int) -> Optional[np.ndarray]:
    """A read-only (N,) integer copy of ``a``, or None."""
    if a is None:
        return None
    v = np.asarray(a)
    if v.ndim == 0:
        v = np.full(n, v)
    if v.shape != (n,):
        raise ValueError(f"{name} must have one entry per transition ({n}), got shape {v.shape}")
    if v.size and not np.all(np.equal(np.mod(v, 1), 0)):
        raise ValueError(f"{name} must hold integers")
    v = v.astype(np.int64)
    v.setflags(write=False)
    return v


def _times(a, n: int) -> Optional[np.ndarray]:
    if a is None:
        return None
    t = np.asarray(a, dtype=float).reshape(-1)
    if t.shape != (n,):
        raise ValueError(f"times must have one entry per transition ({n}), got {t.shape}")
    if not np.all(np.isfinite(t)):
        raise ValueError("times must be finite")
    t = t.copy()
    t.setflags(write=False)
    return t


class TransitionData:
    """Transitions :math:`(x_i, u_i, x_i^+)` with optional measured outputs (roadmap M1.4).

    Parameters
    ----------
    states : (N, n_x) array of states :math:`x_i` (exact, or readings when the sampling record
        says so), or None for output-only data.
    inputs : (N, n_u) array of inputs :math:`u_i` (``n_u`` may be 0).
    successors : (N, n_x) array of successors :math:`x_i^+` (as the states); given exactly when
        ``states`` is. When ``n_x = 0`` (a static map) it holds the map's values, of any
        width.
    outputs : optional (N, n_y) array of measured outputs of the states.
    successor_outputs : optional (N, n_y) array of measured outputs of the successors.
    sampling : optional :class:`~ddma.core.Sampling`, how the transitions were drawn
        (default: ``Sampling()``, scheme ``"unknown"``, which only worst-case statements
        accept).
    run, step : optional (N,) integers: the run (trajectory) and the time step of each row.
        Given together. Two rows of one run with steps k and k + 1 must satisfy
        :math:`x_k^+ = x_{k+1}` exactly (ADHS 2024, Sec. 2), which is checked.
    batch : optional (N,) integers: the update batch each row arrived in
        (:meth:`extend`, :meth:`since`).
    times : optional (N,) time stamps :math:`t_i` of the states (sampled continuous-time
        data; the successor is at :math:`t_i + \\tau`, ``sampling.period``).

    A 1-D array is read as N scalars (one column), unlike the plain-array functions, which
    read a 1-D array as one row. ``n_x`` may be 0 (a static map: ``inputs`` holds its
    argument and ``successors`` its values, of any width, as in
    :meth:`ddma.benchmarks.Benchmark.sample_data`). Output-only data (no states) needs both
    ``outputs`` and ``successor_outputs``. The arrays are read-only copies. Two records are
    equal when all their arrays (index arrays included) are equal; the sampling record
    describes the draw and is not compared.
    """

    __slots__ = ("states", "inputs", "successors", "outputs", "successor_outputs",
                 "sampling", "run", "step", "batch", "times")  # fmt: skip

    def __init__(
        self,
        states=None,
        inputs=None,
        successors=None,
        *,
        outputs=None,
        successor_outputs=None,
        sampling=None,
        run=None,
        step=None,
        batch=None,
        times=None,
    ):
        from .sampling import Sampling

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
        if sampling is None:
            sampling = Sampling()
        elif not isinstance(sampling, Sampling):
            raise TypeError("sampling must be a ddma.core.Sampling")
        if (run is None) != (step is None):
            raise ValueError("give run and step together (trajectory data), or neither")
        r, k = _index(run, "run", n), _index(step, "step", n)
        object.__setattr__(self, "sampling", sampling)
        object.__setattr__(self, "run", r)
        object.__setattr__(self, "step", k)
        object.__setattr__(self, "batch", _index(batch, "batch", n))
        object.__setattr__(self, "times", _times(times, n))
        if r is not None:
            self._check_runs()

    def _check_runs(self):
        """Rows (r, k) and (r, k + 1) must chain: successor of the first = state of the
        second; no (run, step) pair twice."""
        order = np.lexsort((self.step, self.run))
        r, k = self.run[order], self.step[order]
        same = r[1:] == r[:-1]
        if np.any(same & (k[1:] == k[:-1])):
            raise ValueError("a (run, step) pair appears twice")
        if self.states is None:
            return
        nxt = same & (k[1:] == k[:-1] + 1)
        if np.any(nxt):
            a, b = order[:-1][nxt], order[1:][nxt]
            if not np.array_equal(self.successors[a], self.states[b]):
                raise ValueError(
                    "trajectory rows do not chain: the successor of step k of a run must "
                    "equal the state of step k + 1 (x_k^+ = x_{k+1})"
                )

    def __setattr__(self, name, value):
        raise AttributeError("TransitionData is immutable")

    def _kwargs(self) -> dict:
        """Every field, as keywords of the constructor."""
        return {f: getattr(self, f) for f in self.__slots__}

    def _with(self, **changes) -> TransitionData:
        kw = self._kwargs()
        kw.update(changes)
        return TransitionData(**kw)

    def __reduce__(self):
        return (_rebuild, (self._kwargs(),))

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

        Raises ValueError for output-only data and for states read with an error
        (:meth:`readings`).
        """
        self._need_states()
        if not self.sampling.exact_states:
            raise ValueError(
                "these states were read by a sensor with an error, and this use needs exact "
                "states; a method that accounts for the error takes readings() and "
                "reading_error (e.g. BoundedDerivativeModel with v_error)"
            )
        return self.readings()

    def readings(self):
        """``(X, U, Xnext)`` as recorded (writable copies): the exact states and successors,
        or their readings :math:`\\hat x = x + v` with :math:`v` in :attr:`reading_error`."""
        self._need_states()
        return self.states.copy(), self.inputs.copy(), self.successors.copy()

    @property
    def reading_error(self):
        """``(lo, hi)``, one entry per column of the successors: the box V of the errors of
        the recorded states and successors; zeros for exact states. Raises ValueError when the
        record says that they were read with an error but holds no box for it."""
        self._need_states()
        box = self._error_box(self.sampling, self.successors.shape[1])
        if box is None:
            raise ValueError("the sampling record holds no box for the error of the readings")
        return box

    @staticmethod
    def _error_box(sampling, n: int):
        """:attr:`reading_error` of data with this record, None when it holds no box."""
        if sampling.exact_states:
            return np.zeros(n), np.zeros(n)
        box = sampling.error_box
        if box is None:
            return None
        lo, hi = box
        if not {"states", "successors"} <= set(sampling.measured):  # one side is exact
            lo, hi = np.minimum(lo, 0.0), np.maximum(hi, 0.0)
        return np.broadcast_to(lo, (n,)).copy(), np.broadcast_to(hi, (n,)).copy()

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
        """The transitions with indices (or boolean mask) ``idx``, in that order.

        The sampling record is kept: a subset of i.i.d. data whose indices and size are
        fixed independently of the data (the first n rows, a random subset) is i.i.d.
        [elementary, ddma]; a subset chosen from the values (e.g. the successors) is not an
        i.i.d. sample of :math:`\\mu`, and the caller must then give a new record
        (``select(idx).with_sampling(...)``). Run, step, batch and time indices follow
        the rows.
        """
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

        kw = {f: pick(getattr(self, f)) for f in self.__slots__ if f != "sampling"}
        return TransitionData(**kw, sampling=self.sampling)

    def with_sampling(self, sampling) -> TransitionData:
        """The same transitions with another :class:`~ddma.core.Sampling` record. For states
        read with an error the new record must say so, with a box at least as large."""
        self._check_reading_record((self,), sampling)
        return self._with(sampling=sampling)

    @staticmethod
    def _joint_reading(parts) -> dict:
        """``measured`` and ``measurement_noise`` of parts put together: the smallest box that
        contains the reading errors of all parts (no box when a part records none); {} when
        every part has exact states."""
        if all(p.sampling.exact_states for p in parts):
            return {}
        from ..geometry.sets import Box
        from ..system.timedomain import Uncertainty

        measured = tuple(dict.fromkeys(f for p in parts for f in p.sampling.measured))
        boxes = [p._error_box(p.sampling, p.successors.shape[1]) for p in parts]
        if any(b is None for b in boxes):
            return {"measured": measured}
        lo, hi = np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0)
        return {"measured": measured, "measurement_noise": Uncertainty(Box(lo, hi))}

    @classmethod
    def _check_reading_record(cls, parts, sampling) -> None:
        """Refuse a record that states a smaller reading error than the parts have (exact parts
        have the box {0})."""
        for p in parts:
            if p.states is None:
                continue
            exact = p.sampling.exact_states
            if exact and (sampling is None or sampling.exact_states):
                continue
            read = set() if exact else {"states", "successors"} & set(p.sampling.measured)
            if sampling is None or not read <= set(sampling.measured):
                raise ValueError(
                    "some states were read with an error; the given record must say so too "
                    "(measured and measurement_noise)"
                )
            d = p.successors.shape[1]
            old, new = (cls._error_box(s, d) for s in (p.sampling, sampling))
            if old is None or new is None:  # no box: reading_error refuses, nothing is claimed
                continue
            if np.any(new[0] > old[0]) or np.any(new[1] < old[1]):
                raise ValueError(
                    "the given record states a smaller reading error than that of the data (its "
                    "box must contain every error, 0 for exact states)"
                )

    @classmethod
    def concatenate(cls, *parts: TransitionData, sampling=None) -> TransitionData:
        """All transitions of ``parts`` in order. Every part must hold the same fields.

        ``sampling`` is the record of the whole; by default it is ``"unknown"``, because
        ddma cannot tell whether the parts are independent draws of one law (the same
        part given twice is not). Runs are renumbered part by part (the runs of a later
        part come after those of the earlier ones); rows of a part without run indices
        become runs of one step each when another part has runs. Batch and time indices
        are kept as they are and must be stored in all parts or none.
        """
        from .sampling import Sampling

        if not parts:
            raise ValueError("give at least one TransitionData")
        if any(p.run is not None for p in parts):
            fixed, offset = [], 0
            for p in parts:
                if p.run is None:  # every row a run of one step (a true transition)
                    run, step = np.arange(len(p)), np.zeros(len(p), dtype=np.int64)
                else:
                    _, run = np.unique(p.run, return_inverse=True)
                    step = p.step
                fixed.append(p._with(run=run + offset, step=step))
                offset += int(run.max()) + 1 if len(p) else 0
            parts = tuple(fixed)
        fields = [f for f in cls.__slots__ if f != "sampling"]
        out = {}
        for f in fields:
            arrays = [getattr(p, f) for p in parts]
            if any(a is None for a in arrays) and not all(a is None for a in arrays):
                raise ValueError(f"{f} is stored in some parts but not in others")
            if arrays[0] is None:
                out[f] = None
            elif arrays[0].ndim == 1:
                out[f] = np.concatenate(arrays)
            else:
                out[f] = np.vstack(arrays)
        if sampling is None:
            sampling = Sampling(note="concatenated parts", **cls._joint_reading(parts))
        else:
            cls._check_reading_record(parts, sampling)
        return cls(**out, sampling=sampling)

    # ------------------------------------------------------------------ trajectories
    @classmethod
    def from_trajectories(cls, trajectories, *, sampling=None, times=None) -> TransitionData:
        """Transitions of runs of a system: ``trajectories`` is a sequence of pairs
        ``(states, inputs)``, ``states`` (T + 1, n_x) and ``inputs`` (T, n_u) for each run.

        Row ``(r, k)`` is the transition :math:`(x_k, u_k, x_{k+1})` of run ``r``, so the
        data satisfy :math:`x_k^+ = x_{k+1}` (ADHS 2024, Sec. 2). ``sampling`` defaults to
        the scheme ``"trajectory"``. ``times``: optional sequence of (T + 1,) time stamps
        per run (the last stamp, of the final state, is not stored).
        """
        from .sampling import Sampling

        X, U, Xn, R, K, Tm = [], [], [], [], [], []
        for r, (xs, us) in enumerate(trajectories):
            xs = np.asarray(xs, dtype=float)
            xs = xs.reshape(-1, 1) if xs.ndim == 1 else xs
            T = xs.shape[0] - 1
            if T < 0:
                raise ValueError(f"run {r} has no state")
            us = np.asarray(us, dtype=float)
            us = us.reshape(T, us.size // T if T else (us.shape[-1] if us.ndim == 2 else 0))
            X.append(xs[:-1])
            Xn.append(xs[1:])
            U.append(us)
            R.append(np.full(T, r))
            K.append(np.arange(T))
            if times is not None:
                t = np.asarray(times[r], dtype=float).reshape(-1)
                if t.shape != (T + 1,):
                    raise ValueError(f"run {r} needs {T + 1} time stamps")
                Tm.append(t[:-1])
        if not X:
            raise ValueError("give at least one trajectory")
        if sampling is None:
            sampling = Sampling("trajectory")
        return cls(
            np.vstack(X),
            np.vstack(U),
            np.vstack(Xn),
            sampling=sampling,
            run=np.concatenate(R),
            step=np.concatenate(K),
            times=None if times is None else np.concatenate(Tm),
        )

    @property
    def is_trajectory_data(self) -> bool:
        """Whether rows carry run and step indices."""
        return self.run is not None

    def runs(self):
        """The runs as ``{r: TransitionData}``, each sorted by step (trajectory data only)."""
        if self.run is None:
            raise ValueError("these transitions carry no run indices")
        out = {}
        for r in np.unique(self.run):
            rows = np.flatnonzero(self.run == r)
            out[int(r)] = self.select(rows[np.argsort(self.step[rows], kind="stable")])
        return out

    # ------------------------------------------------------------------ updates
    def extend(self, more: TransitionData, sampling=None) -> TransitionData:
        """These transitions followed by ``more``, a new update batch (incremental data).

        Rows of ``self`` without batch indices become batch 0; the rows of ``more`` get the
        next batch number. Trajectory runs of ``more`` are renumbered after those of
        ``self``. ``sampling`` is the record of the whole. By default (a rule of ddma) two
        trajectory data sets give trajectory data (every row is still a step of a true
        run; laws are dropped), and anything else gives ``"unknown"``: ddma cannot tell
        whether two parts are independent draws of one law (``d.extend(d)`` is not), so
        whoever knows passes ``sampling=``.
        """
        from .sampling import Sampling

        if not isinstance(more, TransitionData):
            raise TypeError("extend takes a TransitionData")
        b0 = self.batch if self.batch is not None else np.zeros(len(self), dtype=np.int64)
        start = int(b0.max()) + 1 if len(self) else 0
        b1 = more.batch - (more.batch.min() if len(more) else 0) + start \
            if more.batch is not None else np.full(len(more), start)  # fmt: skip
        a, b = self._with(batch=b0), more._with(batch=b1)
        if sampling is None:
            if self.sampling.scheme == more.sampling.scheme == "trajectory":
                scheme, note = "trajectory", "extended trajectory data"
            else:
                scheme, note = "unknown", "extended with a batch; draw not known to be i.i.d."
            sampling = Sampling(scheme, note=note, **self._joint_reading((self, more)))
        return TransitionData.concatenate(a, b, sampling=sampling)

    def since(self, batch: int) -> TransitionData:
        """The rows of update batches ``>= batch`` (what a model that saw the earlier
        batches still has to learn; e.g. ``BoundedDerivativeModel.update``)."""
        if self.batch is None:
            raise ValueError("these transitions carry no batch indices")
        return self.select(self.batch >= int(batch))

    # ------------------------------------------------------------------ frames
    def transform(self, state_map: Callable, input_map: Optional[Callable] = None, *,
                  name: str = "Phi") -> TransitionData:  # fmt: skip
        """The data in new coordinates: :math:`(\\Phi(x_i), \\Psi(u_i), \\Phi(x_i^+))`.

        ``state_map`` :math:`\\Phi` and ``input_map`` :math:`\\Psi` (None: the identity)
        are vectorized on rows, and must be bijections (measurable with measurable inverses
        for the image law). Only forward evaluations at the data points are needed; the
        transformed data are transitions of the system written in the new coordinates
        [elementary]. Measured outputs are
        kept as they are (a change of state coordinates does not change what was measured).
        The sampling record gets the image law and the frame name
        (:meth:`ddma.core.Sampling.transformed`). The assumptions of a method (monotone,
        Jacobian bounds, ...) are statements in one frame and must hold, or be re-derived,
        in the new one; relations and guarantees under a coordinate change are new work
        (theory register R-0050, new).
        """
        if self.states is None:
            raise ValueError("output-only data have no states to transform")
        n = len(self)
        n_x = self.n_x

        if n_x and n:  # one evaluation of Phi, so that rows of a run still chain exactly
            both = np.asarray(state_map(np.vstack([self.states, self.successors])), float)
            both = both.reshape(2 * n, -1)
            X, Xn = both[:n], both[n:]
        else:
            X, Xn = self.states, self.successors
        U = self.inputs if input_map is None or n == 0 else np.asarray(
            input_map(self.inputs), dtype=float).reshape(n, -1)  # fmt: skip
        sampling = self.sampling.transformed(state_map, input_map, name, n_x)
        return self._with(states=X, inputs=U, successors=Xn, sampling=sampling)

    # ------------------------------------------------------------------ records
    def to_dict(self) -> dict:
        """Plain fields (lists of rows, None for absent fields), as the MATLAB struct of
        ``ddma.transition_data`` holds them (absent fields there are empty). Run, step,
        batch and time indices and the sampling record are added only when present (the
        MATLAB struct does not hold them yet)."""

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
            **{f: getattr(self, f).tolist() for f in (*_INDEX_FIELDS, "times")
               if getattr(self, f) is not None},
            **({} if self.sampling.to_dict() == _plain_sampling()
               else {"sampling": self.sampling.to_dict()}),
        }  # fmt: skip

    @classmethod
    def from_dict(cls, d: dict) -> TransitionData:
        """Inverse of :meth:`to_dict` (the sampling record through
        :meth:`ddma.core.Sampling.from_dict`, which keeps the plain fields only)."""
        from .sampling import Sampling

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
            sampling=None if d.get("sampling") is None else Sampling.from_dict(d["sampling"]),
            **{f: d.get(f) for f in (*_INDEX_FIELDS, "times")},
        )

    def __eq__(self, other) -> bool:
        if not isinstance(other, TransitionData):
            return NotImplemented
        for f in self.__slots__:
            if f == "sampling":
                continue
            a, b = getattr(self, f), getattr(other, f)
            if (a is None) != (b is None):
                return False
            if a is not None and (a.shape != b.shape or not np.array_equal(a, b)):
                return False
        return True

    __hash__ = None

    def __repr__(self) -> str:
        kind = "outputs only"
        if self.has_states:
            kind = "exact states" if self.sampling.exact_states else "states read with an error"
        y = f", n_y={self.n_y}" if self.has_outputs else ""
        more = "" if self.sampling.scheme == "unknown" else f", {self.sampling.scheme}"
        if self.run is not None:
            more += f", {len(np.unique(self.run))} runs"
        if self.batch is not None:
            more += f", {len(np.unique(self.batch))} batches"
        return (f"TransitionData(N={len(self)}, n_x={self.n_x}, n_u={self.n_u}{y}, "
                f"{kind}{more})")  # fmt: skip


def _rebuild(kwargs):
    return TransitionData(**kwargs)


def as_transition_arrays(X, U=None, Xnext=None, needs=None):
    """``(X, U, Xnext)`` from a :class:`TransitionData` or from the three arrays themselves.

    The entry point of functions that take transitions: pass either a record as ``X`` (and
    nothing for ``U``, ``Xnext``) or three arrays, which are returned unchanged. With a
    record, ``needs`` (a :class:`~ddma.core.DataNeeds`; default
    :data:`~ddma.core.bound.sampling.ANY_TRUE_TRANSITIONS`, exact states drawn in any way) is
    checked first (:func:`ddma.core.require`). Plain arrays carry no sampling record, so
    nothing is checked for them.
    """
    if isinstance(X, TransitionData):
        if U is not None or Xnext is not None:
            raise ValueError("pass a TransitionData alone, without U and Xnext")
        from .sampling import ANY_TRUE_TRANSITIONS, require

        needs = ANY_TRUE_TRANSITIONS if needs is None else needs
        require(X, needs)
        return X.arrays() if needs.exact_states else X.readings()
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
