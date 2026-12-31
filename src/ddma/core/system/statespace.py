"""State-space system classes (roadmap M1.5): systems known from a model.

Three records on the :class:`~ddma.core.System` signature of M1.1:

* :class:`DiscreteTimeSystem`: :math:`x^+ = f(x, u, w)`, with an optional known part
  :math:`g` when a source splits the dynamics into a known and an unknown part
  (thesis Ch. 4: :math:`x^+ \\in f(x, u) + g(x, u) + W`);
* :class:`ContinuousTimeSystem`: :math:`\\dot x = f(x, u, w)`;
  :meth:`~ContinuousTimeSystem.discretize` gives a :class:`DiscreteTimeSystem` that approximates,
  by a numerical integrator, the moves of the time-:math:`\\tau` sampled system under
  constant input and disturbance signals (Pola and Tabuada 2009, Def. 3.2);
* :class:`LinearSystem`: :math:`x^+ = A x + B u + E w + c` (or :math:`\\dot x = \\dots`),
  :math:`y = C x + D u`, built directly or from a python-control state-space system or
  transfer function (:meth:`LinearSystem.from_control`).

Dynamics are capabilities (core interface spec): every record here offers point dynamics
(``step`` or ``rhs``), and a discrete-time :class:`LinearSystem` also offers the box form of
the model contract (``successor_box``, M1.2). Each record declares what it offers in
``capabilities()``, which :func:`ddma.core.has` reads (a continuous-time
:class:`LinearSystem` has a ``step`` method that raises, so a structural ``isinstance`` is
not the answer). The same
:class:`ddma.SymbolicAbstraction` code abstracts it as abstracts a learned
:class:`~ddma.core.DataDrivenSystem`. A system with point dynamics produces data:
:meth:`DiscreteTimeSystem.sample_transitions` returns a :class:`~ddma.core.TransitionData`.

Sets need no box hull: the spaces are any ``SetLike``; only sampling asks for a
``Sampleable`` set and only ``successor_box`` asks for boxes. The class design is new (core
interface spec, 6 Dec 2026). Python and MATLAB agree (``ddma.discrete_time_system``,
``ddma.continuous_time_system``, ``ddma.linear_system``, ``ddma.discretize``,
``ddma.sample_transitions``).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..bound.dynamics import BoxDynamics, PointDynamics, SetDynamics, VectorField
from ..capability import has
from ..geometry.sets import Box, Sampleable
from .systems import DirectOutput, _SignatureMixin, identity_output
from .timedomain import ContinuousTime, DiscreteTime, SampledFrom, Uncertainty

__all__ = [
    "ContinuousTimeSystem",
    "DiscreteTimeSystem",
    "LinearSystem",
    "rk4_step",
]


def _dim(space) -> int | None:
    d = getattr(space, "dim", None)
    return None if d is None else int(d)


def _rows(a, k: int, n: int, name: str) -> np.ndarray:
    """``a`` as a (k, n) float array; ``None`` gives zeros; a 1-D array of length n is one
    row (broadcast to k rows)."""
    if a is None:
        return np.zeros((k, n))
    m = np.asarray(a, dtype=float)
    if m.ndim <= 1:
        m = m.reshape(1, -1) if n else np.zeros((1, 0))
    if m.shape[1] != n:
        raise ValueError(f"{name} must have {n} columns, got shape {m.shape}")
    if m.shape[0] == 1 and k > 1:
        m = np.repeat(m, k, axis=0)
    if m.shape[0] != k:
        raise ValueError(f"{name} has {m.shape[0]} rows, expected {k}")
    return m


def _batch(sys, x, u, w):
    """Rows (x, u, w) with matching counts, and whether the call was for a single point."""
    n_x, n_u, n_w = sys.n_x, sys.n_u, sys.n_w
    single = np.ndim(x) <= 1
    xa = np.asarray(x, dtype=float)
    k = 1 if single else xa.shape[0]
    X = _rows(xa, k, n_x, "x")
    U = _rows(u, k, n_u, "u")
    W = _rows(w, k, n_w, "w")
    return X, U, W, single


def _checked(out, k: int, n: int) -> np.ndarray:
    """The dynamics' value as (k, n); a 1-D array of length k is accepted when n = 1."""
    a = np.asarray(out, dtype=float)
    if a.ndim == 1 and n == 1 and a.size == k:
        a = a.reshape(k, 1)
    if a.shape != (k, n):
        raise ValueError(f"the dynamics returned shape {a.shape}, expected {(k, n)}")
    return a


def _sample_set(space, rng, n: int, what: str) -> np.ndarray:
    if not has(space, Sampleable):
        raise TypeError(f"cannot sample {what}: its set is not Sampleable")
    s = np.asarray(space.sample(rng, n), dtype=float)
    return s.reshape(int(n), -1)


def _sample_uncertainty(unc, rng, n: int, n_w: int) -> np.ndarray:
    """Disturbance values: from the distribution when given, else uniform on the support."""
    if n_w == 0:
        return np.zeros((n, 0))
    if unc is None:
        raise ValueError("the system has a disturbance input but no disturbance set or law")
    if unc.distribution is not None:
        return np.asarray(unc.distribution.sample(rng, n), dtype=float).reshape(n, n_w)
    return _sample_set(unc.support, rng, n, "the disturbance").reshape(n, n_w)


def _data_disturbance(system):
    """How :func:`_sample_uncertainty` draws :math:`w` for data, as an Uncertainty."""
    from ..bound.sampling import SetLaw
    from .timedomain import Uncertainty

    d = getattr(system, "disturbance", None)
    if d is None or int(getattr(system, "n_w", 0) or 0) == 0:
        return None
    if d.distribution is not None:
        return d
    return Uncertainty(d.support, SetLaw(d.support))


def _reading_record(system) -> dict:
    """The fields ``measured`` and ``measurement_noise`` of the :class:`~ddma.core.Sampling`
    of data from ``system``; {} when it has no measurement noise."""
    from ..bound.sampling import SetLaw
    from .timedomain import Uncertainty

    v = getattr(system, "measurement_noise", None)
    if v is None:
        return {}
    if v.distribution is None:  # drawn uniformly on the support
        v = Uncertainty(v.support, SetLaw(v.support))
    fields = ("states", "successors")
    if not _reads_state(system):
        fields = ("outputs", "successor_outputs")
    return {"measured": fields, "measurement_noise": v}


def _reads_state(system) -> bool:
    """Whether the sensor shows the whole state (the output map is the identity)."""
    from .systems import identity_output

    return system.output_map is identity_output


def _measured(system, rng, x) -> np.ndarray:
    """Sensor values :math:`H(x) + v` of the rows of ``x``, a fresh :math:`v` per row, drawn
    from its law, or uniformly on its support when no law is given."""
    k = x.shape[0]
    y = x if _reads_state(system) else np.asarray(system.output_map(x), float).reshape(k, -1)
    noise = system.measurement_noise
    for name in ("support", "distribution"):
        d = _dim(getattr(noise, name))
        if d is not None and d != y.shape[1]:
            raise ValueError(f"the measurement noise has dim {d}, the output {y.shape[1]}")
    return y + _sample_uncertainty(noise, rng, k, y.shape[1])


def _observed_transitions(system, rng, X, U, Xn, sampling):
    """The transitions as the system's sensor shows them (exact without measurement noise)."""
    from ..bound.data import TransitionData

    if system.measurement_noise is None:
        return TransitionData(X, U, Xn, sampling=sampling)
    Y, Yn = _measured(system, rng, X), _measured(system, rng, Xn)
    if _reads_state(system):
        return TransitionData(Y, U, Yn, sampling=sampling)
    return TransitionData(None, U, None, outputs=Y, successor_outputs=Yn, sampling=sampling)


def _iid_record(system, states, inputs):
    """The :class:`~ddma.core.Sampling` of :meth:`DiscreteTimeSystem.sample_transitions`:
    i.i.d. points, :math:`x` and :math:`u` drawn independently from their sets."""
    from ..bound.sampling import ProductLaw, Sampling, SetLaw

    laws = {"z": ProductLaw((SetLaw(states), SetLaw(inputs)))}
    noise = getattr(system, "noise", None)
    if noise is not None:  # a random system
        laws["noise"] = noise.distribution
    return Sampling(
        "iid",
        laws=laws,
        disturbance=_data_disturbance(system),
        period=getattr(system.time, "period", None),
        source=f"{system.name or type(system).__name__}.sample_transitions",
        **_reading_record(system),
    )


def _n_w_of(disturbance, n_w):
    if n_w is not None:
        return int(n_w)
    if disturbance is None:
        return 0
    d = _dim(getattr(disturbance, "support", None))
    if d is None:
        raise ValueError("give n_w: the disturbance support has no dimension")
    return d


def _labels(names) -> tuple:
    """Labels as a tuple of strings; a single string is one label (not its letters)."""
    if names is None:
        return ()
    if isinstance(names, str):
        return (names,)
    return tuple(names)


def _as_uncertainty(w):
    """A set given for the disturbance or the noise is its support."""
    if w is None or isinstance(w, Uncertainty):
        return w
    return Uncertainty(support=w)


class _PointSystem(_SignatureMixin):
    """Common part of the state-space records: dimensions, uncertainties, names."""

    def __post_init__(self):
        for k in ("state_names", "input_names", "disturbance_names"):
            object.__setattr__(self, k, _labels(getattr(self, k, ())))
        object.__setattr__(self, "disturbance", _as_uncertainty(self.disturbance))
        object.__setattr__(self, "measurement_noise", _as_uncertainty(self.measurement_noise))
        object.__setattr__(self, "n_w", _n_w_of(self.disturbance, self.n_w))
        sup = None if self.disturbance is None else self.disturbance.support
        if _dim(sup) is not None and _dim(sup) != self.n_w:
            raise ValueError(f"n_w is {self.n_w} but the disturbance support has dim {_dim(sup)}")
        for name, space in (("n_x", self.state_space), ("n_u", self.input_space)):
            d = _dim(space)
            if d is None:
                raise ValueError(f"{name}: the space has no dimension (needs a Euclidean set)")
            object.__setattr__(self, name, d)
        super().__post_init__()

    n_x: int = 0
    n_u: int = 0

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        out = self._signature_dict()
        out.update({"n_x": self.n_x, "n_u": self.n_u, "n_w": self.n_w})
        return out


@dataclass(frozen=True, eq=False)
class DiscreteTimeSystem(_PointSystem):
    """:math:`x^+ = f(x, u, w)` known from a model (roadmap M1.5).

    Parameters
    ----------
    dynamics : callable ``f(x, u, w)`` on rows: ``x`` (k, n_x), ``u`` (k, n_u), ``w``
        (k, n_w); returns (k, n_x). It is called on 2-D arrays only.
    state_space, input_space : Euclidean ``SetLike`` (e.g. :class:`~ddma.core.Box`); their
        ``dim`` gives n_x and n_u.
    disturbance : :class:`~ddma.core.Uncertainty`, or a set (taken as its support), or None.
    n_w : number of disturbance inputs; read from the disturbance support when omitted.
    known_part : optional :math:`g(x, u)` on rows, when the source splits the dynamics as
        :math:`f + g` (thesis Ch. 4); ``dynamics`` is still the whole right-hand side.
    output_space, output_map, initial, time, measurement_noise, name : the signature of
        :class:`~ddma.core.System` (defaults: :math:`Y = X`, :math:`H` the identity,
        :math:`X_0 = X`, discrete time with no period, no measurement noise).
    state_names, input_names, disturbance_names : labels of the coordinates (kept by
        :meth:`ContinuousTimeSystem.sample` and the ``as_*`` conversions; not part of
        ``to_dict``).

    Capabilities: point dynamics :meth:`step`, :meth:`simulate`, and data
    :meth:`sample_transitions`. It offers no set-valued successors: a sound successor set of
    a nonlinear model needs a method of its own (with its own guarantee).
    """

    def capabilities(self) -> tuple:
        """What :func:`ddma.core.has` reports: point dynamics."""
        return (PointDynamics,)

    dynamics: Callable = None
    state_space: Any = None
    input_space: Any = None
    disturbance: Any = None
    n_w: int | None = None
    known_part: Callable | None = None
    output_space: Any = None
    initial: Any = None
    time: Any = field(default_factory=DiscreteTime)
    measurement_noise: Any = None
    output_map: Callable | None = None
    name: str = ""
    state_names: tuple = ()
    input_names: tuple = ()
    disturbance_names: tuple = ()

    def __post_init__(self):
        if not callable(self.dynamics):
            raise TypeError("dynamics must be callable f(x, u, w)")
        if not isinstance(self.time, DiscreteTime):
            raise TypeError("a DiscreteTimeSystem has a DiscreteTime time domain")
        super().__post_init__()

    def step(self, x, u, w=None) -> np.ndarray:
        """:math:`x^+ = f(x, u, w)` for one point (1-D ``x``) or rows (2-D ``x``); ``w``
        defaults to zero, and a single row of ``u`` or ``w`` is used for every ``x``."""
        X, U, W, single = _batch(self, x, u, w)
        out = _checked(self.dynamics(X, U, W), X.shape[0], self.n_x)
        return out[0] if single else out

    def simulate(self, x0, inputs, disturbances=None) -> np.ndarray:
        """Trajectory :math:`x_0, \\dots, x_N`, shape (N + 1, n_x), for ``inputs`` (N, n_u)
        and ``disturbances`` (N, n_w; zero if omitted)."""
        inputs = np.asarray(inputs, dtype=float)
        if inputs.shape[1:] != (0,) or self.n_u:  # (N, 0): N steps of a system without inputs
            inputs = inputs.reshape(-1, self.n_u)
        N = inputs.shape[0]
        W = _rows(disturbances, N, self.n_w, "disturbances") if N else np.zeros((0, self.n_w))
        xs = np.empty((N + 1, self.n_x))
        xs[0] = np.asarray(x0, dtype=float).reshape(self.n_x)
        for k in range(N):
            xs[k + 1] = self.step(xs[k], inputs[k], W[k])
        return xs

    def sample_transitions(self, rng, n: int, *, states=None, inputs=None):
        """``n`` transitions :math:`(x_i, u_i, f(x_i, u_i, w_i))` as a
        :class:`~ddma.core.TransitionData`.

        States are drawn from ``states`` (a ``Sampleable`` set, default the state space),
        inputs from ``inputs`` (default the input space), in that order, then the
        disturbance from its law, or uniformly on its support when no law is given (a
        choice of ddma, as in the benchmark records; a worst-case guarantee does not depend
        on it). The record's sampling (:class:`~ddma.core.Sampling`) is ``"iid"`` with
        the product law of the two sets' own ``sample`` and the disturbance's law.

        With ``measurement_noise`` the sensor values are recorded instead of the true ones: a
        value plus an error :math:`v`, drawn last and separately for each state and each
        successor (from its law, or uniformly on its support). When the output is the whole
        state the data hold readings :math:`\\hat x_i = x_i + v_i`, :math:`\\hat x_i^+ = x_i^+ +
        v_i'` in place of the states (:meth:`~ddma.core.TransitionData.readings`), and
        methods that need exact states refuse them. With another output map :math:`H` they
        hold the outputs :math:`H(x_i) + v_i` only, from which no method of ddma learns yet.
        """
        n = int(n)
        Xs = self.state_space if states is None else states
        Us = self.input_space if inputs is None else inputs
        X = _sample_set(Xs, rng, n, "the states")
        U = _sample_set(Us, rng, n, "the inputs")
        W = _sample_uncertainty(self.disturbance, rng, n, self.n_w)
        return _observed_transitions(self, rng, X, U, self.step(X, U, W), _iid_record(self, Xs, Us))

    def sample_trajectories(self, rng, runs: int, length: int, *, initial=None, inputs=None):
        """``runs`` runs of ``length`` steps as trajectory data
        (:meth:`ddma.core.TransitionData.from_trajectories`, scheme ``"trajectory"``).

        Each run starts in a state drawn from ``initial`` (default the initial set
        :math:`X_0`), takes inputs drawn independently at every step from ``inputs``
        (default the input space) and a disturbance drawn as in
        :meth:`sample_transitions`. Runs are not stopped when they leave the state space
        (the data are true transitions wherever they go). Consecutive rows of a run are not
        independent: estimates with a confidence level refuse such data
        (:data:`ddma.core.INDEPENDENT_DRAWS`); worst-case models accept them (ADHS 2024,
        Sec. 2). With ``measurement_noise`` each state of a run is read once, with its own
        error drawn after the runs, and recorded as in :meth:`sample_transitions`.
        """
        from ..bound.data import TransitionData
        from ..bound.sampling import Sampling, SetLaw

        runs, length = int(runs), int(length)
        if runs < 1 or length < 1:
            raise ValueError("give at least one run of at least one step")
        X0 = self.initial if initial is None else initial
        X0 = self.state_space if X0 is None else X0
        Us = self.input_space if inputs is None else inputs
        x = _sample_set(X0, rng, runs, "the initial states")
        trajs = [np.empty((length + 1, self.n_x)) for _ in range(runs)]
        us = [np.empty((length, self.n_u)) for _ in range(runs)]
        for r in range(runs):
            trajs[r][0] = x[r]
        for k in range(length):
            U = _sample_set(Us, rng, runs, "the inputs")
            W = _sample_uncertainty(self.disturbance, rng, runs, self.n_w)
            x = self.step(x, U, W)
            for r in range(runs):
                us[r][k] = U[r]
                trajs[r][k + 1] = x[r]
        sampling = Sampling(
            "trajectory",
            laws={"x0": SetLaw(X0), "u": SetLaw(Us)},
            disturbance=_data_disturbance(self),
            period=getattr(self.time, "period", None),
            source=f"{self.name or type(self).__name__}.sample_trajectories",
            **_reading_record(self),
        )
        if self.measurement_noise is None:
            return TransitionData.from_trajectories(zip(trajs, us), sampling=sampling)
        # one reading per state, so the rows of a run chain in the readings too
        data = TransitionData.from_trajectories(
            zip([_measured(self, rng, x) for x in trajs], us), sampling=sampling
        )
        if _reads_state(self):
            return data
        return TransitionData(
            None, data.inputs, None, outputs=data.states, successor_outputs=data.successors,
            sampling=sampling, run=data.run, step=data.step,
        )  # fmt: skip

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        out = super().to_dict()
        out["known_part"] = self.known_part is not None
        return out


def rk4_step(rhs: Callable, x, u, w, tau: float, substeps: int = 10) -> np.ndarray:
    """``substeps`` classical Runge-Kutta steps of length ``tau / substeps`` of
    :math:`\\dot x = f(x, u, w)` with ``u`` and ``w`` held constant (rows of 2-D arrays).

    A numerical approximation with no error bound: it is meant for simulation and data, not
    for guarantees.
    """
    h = float(tau) / int(substeps)
    x = np.asarray(x, dtype=float)
    for _ in range(int(substeps)):
        k1 = rhs(x, u, w)
        k2 = rhs(x + 0.5 * h * k1, u, w)
        k3 = rhs(x + 0.5 * h * k2, u, w)
        k4 = rhs(x + h * k3, u, w)
        x = x + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return x


@dataclass(frozen=True, eq=False)
class ContinuousTimeSystem(_PointSystem):
    """:math:`\\dot x = f(x, u, w)` known from a model (roadmap M1.5).

    The parameters are those of :class:`DiscreteTimeSystem`, with ``vector_field`` in place
    of ``dynamics`` and a :class:`~ddma.core.ContinuousTime` time domain. Capability: the
    vector field :meth:`rhs`; :meth:`discretize` gives point dynamics in discrete time.
    """

    def capabilities(self) -> tuple:
        """What :func:`ddma.core.has` reports: the vector field."""
        return (VectorField,)

    vector_field: Callable = None
    state_space: Any = None
    input_space: Any = None
    disturbance: Any = None
    n_w: int | None = None
    output_space: Any = None
    initial: Any = None
    time: Any = field(default_factory=ContinuousTime)
    measurement_noise: Any = None
    output_map: Callable | None = None
    name: str = ""
    state_names: tuple = ()
    input_names: tuple = ()
    disturbance_names: tuple = ()

    def __post_init__(self):
        if not callable(self.vector_field):
            raise TypeError("vector_field must be callable f(x, u, w)")
        if not isinstance(self.time, ContinuousTime):
            raise TypeError("a ContinuousTimeSystem has a ContinuousTime time domain")
        super().__post_init__()

    def rhs(self, x, u, w=None) -> np.ndarray:
        """:math:`f(x, u, w)` for one point or rows (as :meth:`DiscreteTimeSystem.step`)."""
        X, U, W, single = _batch(self, x, u, w)
        out = _checked(self.vector_field(X, U, W), X.shape[0], self.n_x)
        return out[0] if single else out

    def discretize(self, tau: float, substeps: int = 10, name: str | None = None):
        """A :class:`DiscreteTimeSystem` with time ``DiscreteTime(period=tau)`` whose step
        integrates the vector field over :math:`[0, \\tau]` with the input and the
        disturbance held constant, by :func:`rk4_step` with ``substeps`` steps: a constant
        input and a constant disturbance on :math:`[0, \\tau]`, which is one label of the
        time-:math:`\\tau` sampled system :math:`T_\\tau` as the Concepts page states it
        (Pola and Tabuada 2009, Def. 3.2; the definition was not re-read at the source for
        this class).

        Sampling is not over-approximation: the result approximates the sampled system
        :math:`T_\\tau` numerically and is meant for simulation and data; a sound set-valued
        model of :math:`T_\\tau` needs a reachability bound (core interface spec), and the
        behaviour between samples is not covered by :math:`T_\\tau`. Holding the
        disturbance constant over a period is a modelling choice of ddma (new): a
        disturbance that varies within the period can move the state further, so data from
        the sampled system do not cover every move of :math:`T_\\tau`, and a model learned
        from them needs a larger :math:`W` to be related to :math:`T_\\tau`.

        The time domain records the link (:class:`~ddma.core.SampledFrom`, scheme
        ``"numerical"``, disturbance held constant), so a guarantee about the result reads
        "at sampling instants" (:func:`ddma.core.time_scope`).
        """
        tau = float(tau)
        if not tau > 0:
            raise ValueError("the sampling period tau must be positive")
        f = self.vector_field
        n_x = self.n_x

        def step(x, u, w):
            def rhs(xx, uu, ww):
                return _checked(f(xx, uu, ww), xx.shape[0], n_x)

            return rk4_step(rhs, x, u, w, tau, substeps)

        return _keep_outputs(
            self,
            DiscreteTimeSystem(
                step,
                self.state_space,
                self.input_space,
                disturbance=self.disturbance,
                n_w=self.n_w,
                output_space=self.output_space,
                initial=self.initial,
                time=DiscreteTime(
                    period=tau,
                    sampled_from=SampledFrom(
                        "numerical",
                        f"classical Runge-Kutta, {int(substeps)} steps per period",
                        disturbance="none"
                        if self.disturbance is None and not self.n_w
                        else "constant",
                    ),
                ),
                measurement_noise=self.measurement_noise,
                output_map=self.output_map,
                name=self.name if name is None else name,
                **_names(self),
            ),
        )

    def sample(self, tau: float, substeps: int = 10, name: str | None = None):
        """Deprecated name of :meth:`discretize` (it collided with ``Sampleable.sample(rng,
        n)``, M1 review D2)."""
        _warn_sample()
        return self.discretize(tau, substeps, name)


def _warn_sample():
    warnings.warn(
        "sample(tau) is deprecated, use discretize(tau): 'sample' is the name of drawing "
        "random points of a set (Sampleable.sample(rng, n))",
        DeprecationWarning,
        stacklevel=3,
    )


def _names(sys) -> dict:
    """The labels of ``sys`` as keyword arguments."""
    return {
        "state_names": sys.state_names,
        "input_names": sys.input_names,
        "disturbance_names": sys.disturbance_names,
    }


def _keep_outputs(source, target):
    """Copy an unset output space (None) from ``source`` to ``target``: the signature
    defaults would otherwise claim :math:`Y = X` again."""
    if source.output_space is None:
        object.__setattr__(target, "output_space", None)
    return target


def _matrix(M, rows: int | None, name: str) -> np.ndarray:
    a = np.atleast_2d(np.asarray(M, dtype=float))
    if rows is not None and a.size == 0 and a.shape[0] != rows:
        a = a.reshape(rows, 0)
    if rows is not None and a.shape[0] != rows:
        raise ValueError(f"{name} must have {rows} rows, got shape {a.shape}")
    a = a.copy()
    a.setflags(write=False)
    return a


class _LinearOutput:
    """The output map :math:`H(x) = C x` a :class:`LinearSystem` builds (a module-level
    class, so the record pickles and ``dataclasses.replace`` recognises it, M1 review C11)."""

    __name__ = "linear_output"

    def __init__(self, C):
        self.C = C

    def __call__(self, x):
        return np.asarray(x, dtype=float) @ self.C.T


class _FeedthroughOutput(DirectOutput):
    """The output map :math:`C x + D u` of a :class:`LinearSystem` with :math:`D \\neq 0`:
    :math:`H(x)` is not defined, so a call without the input raises."""

    __name__ = "linear_output_with_feedthrough"

    def __init__(self, C, D):
        super().__init__(_LinearSum(C, D), np.asarray(D) != 0)


class _LinearSum:
    """:math:`(x, u) \\mapsto C x + D u` on rows."""

    def __init__(self, C, D):
        self.C, self.D = C, D

    def __call__(self, x, u):
        return x @ self.C.T + u @ self.D.T


@dataclass(frozen=True, eq=False)
class LinearSystem(_PointSystem):
    """:math:`x^+ = A x + B u + E w + c` (discrete time) or :math:`\\dot x = A x + B u + E w
    + c` (continuous time), with output :math:`y = C x + D u` (roadmap M1.5).

    ``E`` defaults to no disturbance input, ``c`` to zero, ``C`` to the identity and ``D``
    to zero; when :math:`C = I` and :math:`D = 0` (given or by default) the outputs are the
    states (:math:`Y = X`). Otherwise the output space is left unset (None) unless given, and
    with :math:`D \\neq 0` the output map :math:`H(x)` raises (see :meth:`output`). A
    disturbance set needs ``E``.

    Capabilities: :meth:`step` (discrete time) or :meth:`rhs` (continuous time); in discrete
    time also the box form of the model contract, :meth:`successor_box` and
    :meth:`successors`, which give the smallest box containing every successor (see
    :meth:`successor_box`). Build one from python-control with :meth:`from_control`.
    """

    A: Any = None
    B: Any = None
    state_space: Any = None
    input_space: Any = None
    E: Any = None
    c: Any = None
    C: Any = None
    D: Any = None
    disturbance: Any = None
    n_w: int | None = None
    output_space: Any = None
    initial: Any = None
    time: Any = field(default_factory=DiscreteTime)
    measurement_noise: Any = None
    output_map: Callable | None = None
    name: str = ""
    state_names: tuple = ()
    input_names: tuple = ()
    disturbance_names: tuple = ()

    def __post_init__(self):
        A = _matrix(self.A, None, "A")
        n = A.shape[0]
        if A.shape != (n, n):
            raise ValueError(f"A must be square, got shape {A.shape}")
        B = _matrix(np.zeros((n, 0)) if self.B is None else self.B, n, "B")
        E = _matrix(np.zeros((n, 0)) if self.E is None else self.E, n, "E")
        c = np.zeros(n) if self.c is None else np.asarray(self.c, dtype=float).reshape(n)
        c = c.copy()
        c.setflags(write=False)
        C = _matrix(np.eye(n) if self.C is None else self.C, None, "C")
        if C.shape[1] != n:
            raise ValueError(f"C must have {n} columns, got shape {C.shape}")
        D = _matrix(np.zeros((C.shape[0], B.shape[1])) if self.D is None else self.D, None, "D")
        if D.shape != (C.shape[0], B.shape[1]):
            raise ValueError(f"D must have shape {(C.shape[0], B.shape[1])}, got {D.shape}")
        identity_out = C.shape == (n, n) and np.array_equal(C, np.eye(n)) and not np.any(D)
        feedthrough = bool(np.any(D))
        for k, v in (("A", A), ("B", B), ("E", E), ("c", c), ("C", C), ("D", D)):
            object.__setattr__(self, k, v)
        if not isinstance(self.time, (DiscreteTime, ContinuousTime)):
            raise TypeError("time must be DiscreteTime or ContinuousTime")
        if self.disturbance is not None and E.shape[1] == 0:
            raise ValueError("a disturbance is given but E has no columns: give E")
        if self.n_w is None:
            object.__setattr__(self, "n_w", E.shape[1])
        # a map built here before (dataclasses.replace passes it back in) is rebuilt from the
        # current C and D, not taken as the user's own map
        built = isinstance(self.output_map, (_LinearOutput, _FeedthroughOutput))
        if built or self.output_map is identity_output:
            object.__setattr__(self, "output_map", None)
            if self.output_space is self.state_space and not identity_out:
                # Y = X was the default of the record replace() copied, not a given set
                object.__setattr__(self, "output_space", None)
        linear_out = self.output_map is None and not identity_out
        object.__setattr__(self, "_linear_out", linear_out)
        if linear_out and feedthrough:
            object.__setattr__(self, "output_map", _FeedthroughOutput(C, D))
        elif linear_out:
            object.__setattr__(self, "output_map", _LinearOutput(C))
        given_y = self.output_space
        super().__post_init__()
        if given_y is None and not identity_out:
            # Y = R^{n_y} is not a set of the core yet: leave it unset rather than claim Y = X
            object.__setattr__(self, "output_space", None)
        dims = {"n_x": (n, self.n_x), "n_u": (B.shape[1], self.n_u), "n_w": (E.shape[1], self.n_w)}
        for name, (want, got) in dims.items():
            if want != got:
                raise ValueError(f"{name}: the matrices give {want}, the sets give {got}")

    def output(self, x, u=None):
        """:math:`y = C x + D u`, or the given ``output_map``.

        When :math:`D \\neq 0` the output depends on the input, so ``u`` is required and the
        record's output map :math:`H(x)` raises: a relation on outputs needs :math:`H(x)`,
        which such a system does not have (the System signature has no input in H).
        """
        if not self._linear_out:
            return super().output(x, u)
        y = np.asarray(x, dtype=float) @ self.C.T
        if np.any(self.D):
            if u is None:
                raise TypeError("the output depends on the input (D != 0): give u")
            y = y + np.asarray(u, dtype=float) @ self.D.T
        return y

    @property
    def is_discrete_time(self) -> bool:
        """True when the time domain is discrete."""
        return isinstance(self.time, DiscreteTime)

    def capabilities(self) -> tuple:
        """What :func:`ddma.core.has` reports, by time domain: point dynamics and the box
        and set forms of the model contract in discrete time, the vector field in
        continuous time. (Both kinds of methods exist on the class and raise in the time
        domain that does not offer them.)"""
        if self.is_discrete_time:
            return (PointDynamics, BoxDynamics, SetDynamics)
        return (VectorField,)

    def _affine(self, X, U, W):
        return X @ self.A.T + U @ self.B.T + W @ self.E.T + self.c

    def step(self, x, u, w=None) -> np.ndarray:
        """:math:`A x + B u + E w + c` for one point or rows (discrete time only)."""
        if not self.is_discrete_time:
            raise TypeError("step is for discrete time; this system has rhs (and discretize)")
        X, U, W, single = _batch(self, x, u, w)
        out = self._affine(X, U, W)
        return out[0] if single else out

    def rhs(self, x, u, w=None) -> np.ndarray:
        """:math:`A x + B u + E w + c` for one point or rows (continuous time only)."""
        if self.is_discrete_time:
            raise TypeError("rhs is for continuous time; this system has step")
        X, U, W, single = _batch(self, x, u, w)
        out = self._affine(X, U, W)
        return out[0] if single else out

    def _w_box(self):
        if self.n_w == 0:
            return np.zeros(0), np.zeros(0)
        sup = None if self.disturbance is None else self.disturbance.support
        if sup is None or not hasattr(sup, "box_hull"):
            raise TypeError("successor_box needs a disturbance support with a box hull")
        hull = sup.box_hull()
        return hull.lo, hull.hi

    def successor_box(self, x_lo, x_hi, u_lo, u_hi) -> tuple:
        """Rows ``(lo, hi)``: the smallest box containing :math:`\\{A x + B u + E w + c : x
        \\in [x_{lo}, x_{hi}], u \\in [u_{lo}, u_{hi}], w \\in \\mathrm{hull}(W)\\}` per row
        (the model contract, box form; discrete time only).

        Each coordinate is a linear function of :math:`(x, u, w)` over a box, so its range is
        :math:`m \\pm r` with :math:`m` the value at the centre and :math:`r = |A|\\,\\rho_x +
        |B|\\,\\rho_u + |E|\\,\\rho_w` (radii :math:`\\rho`, absolute values entrywise), and
        both ends are attained at vertices [elementary]: for a full-dimensional box this is
        the image of a polytope under an affine map, the convex hull of the vertex images
        (Belta et al. 2017, App. A.3, Eq. (A.4), ``belta2017formal``); degenerate and
        unbounded boxes follow from the same coordinate-wise argument, not from the
        citation. The set itself is a
        zonotope; sets beyond boxes arrive with roadmap M3. The disturbance enters through
        the box hull of its support, which is exact when the support is a box. Smallest and
        sound in exact arithmetic; floating-point rounding (about 1e-16) is not directed,
        as in the other box computations of ddma. Infinite bounds are allowed: then each end
        is computed from the vertex form :math:`\\sum_j \\max(a_j \\ell_j, a_j h_j)` with
        :math:`0 \\cdot \\infty = 0`, so a coordinate that does not depend on an unbounded
        variable stays bounded (M1 review, C1).
        """
        if not self.is_discrete_time:
            raise TypeError("successor_box needs discrete time (discretize the system first)")
        x_lo, x_hi = (np.atleast_2d(np.asarray(a, dtype=float)) for a in (x_lo, x_hi))
        u_lo, u_hi = (np.atleast_2d(np.asarray(a, dtype=float)) for a in (u_lo, u_hi))
        if np.any(x_lo > x_hi) or np.any(u_lo > u_hi):
            raise ValueError("successor_box needs lo <= hi")
        w_lo, w_hi = self._w_box()
        for a, b in ((x_lo, x_hi), (u_lo, u_hi), (w_lo, w_hi)):
            if np.any(np.isinf(a) & (a == b)):
                raise ValueError("successor_box needs bounds that are not both +inf or both -inf")
        with np.errstate(invalid="ignore"):  # inf - inf on rows replaced below
            mid = (
                0.5 * (x_lo + x_hi) @ self.A.T
                + 0.5 * (u_lo + u_hi) @ self.B.T
                + 0.5 * (w_lo + w_hi) @ self.E.T
                + self.c
            )
            rad = (
                0.5 * (x_hi - x_lo) @ np.abs(self.A).T
                + 0.5 * (u_hi - u_lo) @ np.abs(self.B).T
                + 0.5 * (w_hi - w_lo) @ np.abs(self.E).T
            )
            lo, hi = mid - rad, mid + rad
        w_finite = bool(np.all(np.isfinite(w_lo)) and np.all(np.isfinite(w_hi)))
        rows = ~np.all(np.isfinite(np.hstack([x_lo, x_hi, u_lo, u_hi])), axis=1) | (not w_finite)
        if np.any(rows):  # vertex form, only on rows with an infinite bound
            vlo = vhi = self.c
            for M, a, b in ((self.A, x_lo, x_hi), (self.B, u_lo, u_hi), (self.E, w_lo, w_hi)):
                a, b = np.atleast_2d(a), np.atleast_2d(b)
                if a.shape[0] == 1 and x_lo.shape[0] > 1:
                    a, b = (np.repeat(v, x_lo.shape[0], axis=0) for v in (a, b))
                l_, h_ = _interval_image(M, a, b)
                vlo, vhi = vlo + l_, vhi + h_
            lo = np.where(rows[:, None], vlo, lo)
            hi = np.where(rows[:, None], vhi, hi)
        return lo, hi

    def successors(self, x_set, u_set) -> Box:
        """A :class:`~ddma.core.Box` containing every successor of ``x_set`` and ``u_set``
        (through their box hulls; :meth:`successor_box`)."""
        from ..bound.dynamics import box_successors

        return box_successors(self, x_set, u_set)

    def simulate(self, x0, inputs, disturbances=None) -> np.ndarray:
        """Trajectory :math:`x_0, \\dots, x_N` (discrete time only), as
        :meth:`DiscreteTimeSystem.simulate`."""
        return self.as_discrete_time_system().simulate(x0, inputs, disturbances)

    def sample_transitions(self, rng, n: int, *, states=None, inputs=None):
        """Data from the model (discrete time only), as
        :meth:`DiscreteTimeSystem.sample_transitions`."""
        return self.as_discrete_time_system().sample_transitions(
            rng, n, states=states, inputs=inputs
        )

    def as_discrete_time_system(self) -> DiscreteTimeSystem:
        """The same discrete-time model as a :class:`DiscreteTimeSystem` (point dynamics)."""
        if not self.is_discrete_time:
            raise TypeError("a continuous-time linear system: use discretize(tau) first")
        return _keep_outputs(
            self,
            DiscreteTimeSystem(
                self._affine,
                self.state_space,
                self.input_space,
                disturbance=self.disturbance,
                n_w=self.n_w,
                output_space=self.output_space,
                initial=self.initial,
                time=self.time,
                measurement_noise=self.measurement_noise,
                output_map=self.output_map,
                name=self.name,
                **_names(self),
            ),
        )

    def as_continuous_time_system(self) -> ContinuousTimeSystem:
        """The same continuous-time model as a :class:`ContinuousTimeSystem`."""
        if self.is_discrete_time:
            raise TypeError("a discrete-time linear system has no vector field")
        return _keep_outputs(
            self,
            ContinuousTimeSystem(
                self._affine,
                self.state_space,
                self.input_space,
                disturbance=self.disturbance,
                n_w=self.n_w,
                output_space=self.output_space,
                initial=self.initial,
                measurement_noise=self.measurement_noise,
                output_map=self.output_map,
                name=self.name,
                **_names(self),
            ),
        )

    def discretize(self, tau: float, substeps: int = 10, name: str | None = None):
        """Continuous time only: :meth:`ContinuousTimeSystem.discretize` (numerical, point
        dynamics). The exact zero-order-hold discretization is not implemented in ddma;
        python-control's ``sample_system`` (``c2d``) followed by :meth:`from_control` gives
        one."""
        return self.as_continuous_time_system().discretize(tau, substeps, name)

    def sample(self, tau: float, substeps: int = 10, name: str | None = None):
        """Deprecated name of :meth:`discretize` (M1 review D2)."""
        _warn_sample()
        return self.discretize(tau, substeps, name)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity): the signature and the matrices."""
        out = super().to_dict()
        for k in ("A", "B", "E", "c", "C", "D"):
            out[k] = np.asarray(getattr(self, k)).tolist()
        return out

    @classmethod
    def from_control(
        cls,
        sys,
        state_space,
        input_space,
        *,
        disturbance_inputs=(),
        disturbance=None,
        **kwargs,
    ) -> LinearSystem:
        """A :class:`LinearSystem` from a python-control ``StateSpace`` or
        ``TransferFunction`` (python-control is an optional dependency, ``pip install
        ddma[control]``).

        A transfer function is first turned into a state-space realization by
        ``control.ss``. A realization is not unique, so ``state_space`` (and every set or
        relation on states) is in the coordinates of the realization python-control
        returns; the input-output behaviour does not depend on that choice. The time domain
        follows ``sys.dt``: 0 is continuous time, a positive number a sampling period,
        ``True`` discrete time with no period given; an unspecified timebase (None) is
        refused unless ``time`` is given (which also overrides ``sys.dt``).

        ``disturbance_inputs`` lists the columns of ``sys``'s inputs that are disturbances
        :math:`w` (their columns of B form E, and their columns of D must be zero);
        ``disturbance`` is their set or :class:`~ddma.core.Uncertainty`. Other keyword
        arguments go to the constructor (``initial``, ``measurement_noise``, ``name``,
        ``output_space``, ...).
        """
        try:
            import control
        except ImportError as e:  # pragma: no cover - exercised only without the extra
            raise ImportError(
                "LinearSystem.from_control needs python-control: pip install ddma[control]"
            ) from e
        if isinstance(sys, control.TransferFunction):
            sys = control.ss(sys)
        if not isinstance(sys, control.StateSpace):
            raise TypeError("expected a python-control StateSpace or TransferFunction")
        A, B, C, D = (np.asarray(m, dtype=float) for m in (sys.A, sys.B, sys.C, sys.D))
        m = B.shape[1]
        dist = sorted({int(i) for i in disturbance_inputs})
        if any(i < 0 or i >= m for i in dist):
            raise ValueError(f"disturbance_inputs must be input indices in 0..{m - 1}")
        ctrl = [i for i in range(m) if i not in dist]
        if dist and np.any(D[:, dist] != 0):
            raise ValueError("a disturbance input with a direct feedthrough (D) is not supported")
        dt = sys.dt
        time = kwargs.pop("time", None)
        if time is None:
            if dt is None:
                raise ValueError(
                    "the python-control system has an unspecified timebase (dt=None): "
                    "give time=DiscreteTime(...) or ContinuousTime()"
                )
            if dt is True:
                time = DiscreteTime()
            elif dt == 0:
                time = ContinuousTime()
            else:
                time = DiscreteTime(period=float(dt))
        return cls(
            A,
            B[:, ctrl],
            state_space,
            input_space,
            E=B[:, dist] if dist else None,
            C=C,
            D=D[:, ctrl],
            disturbance=disturbance,
            n_w=len(dist),
            time=time,
            **kwargs,
        )


def _interval_image(M, lo, hi):
    """Rows ``(lo, hi)`` of the range of :math:`v \\mapsto M v` over the boxes
    ``[lo, hi]`` (one per row), with :math:`0 \\cdot \\infty = 0` (elementary interval
    arithmetic). ``M`` is (k, n), ``lo`` and ``hi`` are (rows, n)."""
    M = np.asarray(M, dtype=float)
    if M.size == 0:
        return np.zeros((lo.shape[0], M.shape[0])), np.zeros((lo.shape[0], M.shape[0]))
    P = M[None, :, :]  # (1, k, n)
    a = lo[:, None, :]
    b = hi[:, None, :]
    with np.errstate(invalid="ignore"):
        pa = np.where(P == 0, 0.0, P * a)
        pb = np.where(P == 0, 0.0, P * b)
    return np.minimum(pa, pb).sum(axis=2), np.maximum(pa, pb).sum(axis=2)
