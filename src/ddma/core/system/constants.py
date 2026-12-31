"""Unknown constants versus disturbances (core requirement 8, CR-4).

A system may be one unknown member of a family :math:`\\Sigma_\\lambda`,
:math:`\\lambda \\in \\Lambda`:

.. math::

    x^+ = f(x, u, w, \\lambda) \\;\\text{(discrete time)} \\quad\\text{or}\\quad
    \\dot x = f(x, u, w, \\lambda) \\;\\text{(continuous time)}.

The **unknown constant** :math:`\\lambda` (a mass, a friction coefficient) takes one value for
the whole run and for the whole data set; the **disturbance** :math:`w` takes a new value at
every step. :class:`ParametricSystem` holds the family; :class:`~ddma.core.UnknownConstants`
(the data contract's record) holds :math:`\\Lambda` and an optional prior.

Three uses, each recorded on the guarantee as a :class:`ConstantScope`
(:attr:`ddma.core.Guarantee.constant_scope`):

(a) **as a disturbance** (:meth:`ParametricSystem.as_disturbance`): the ordinary system
    :math:`x^+ = f(x, u, (w, \\lambda))` with disturbance :math:`(w, \\lambda) \\in W \\times
    \\Lambda'`. Every behaviour of every member :math:`\\Sigma_\\lambda`,
    :math:`\\lambda \\in \\Lambda'`, is a behaviour of it (take the constant sequence
    :math:`\\lambda_k = \\lambda`), so a robust result for it (safety, reach-avoid, an
    over-approximating abstraction) holds for every member, and even if :math:`\\lambda`
    changed at every step (scope ``"varying"``) [elementary]. It may be conservative: the
    adversary may move :math:`\\lambda`.
(b) **for every value, constant known at the start** (:func:`for_each_piece`): split
    :math:`\\Lambda` into pieces :math:`\\Lambda_1, \\dots, \\Lambda_p`, solve use (a) on each
    piece, and keep one result per piece with scope ``"every_value"`` on that piece. When
    :math:`\\lambda` is known before the run (the truck is weighed), the result of a piece
    that contains it applies (:meth:`ConstantPieces.for_value`). Anas decided on
    14 Dec 2026 that "a result for every value" means this reading in CR-4; one controller
    for every value without knowing it is the problem of controllers that see only part of
    the state (requirement 1, CR-6), for which :meth:`ParametricSystem.augmented` leaves the
    room: :math:`\\lambda` becomes a state coordinate with :math:`\\lambda^+ = \\lambda`
    that the output map does not show.
(c) **shrink from data** (:func:`consistent_constants`): the values of :math:`\\Lambda`
    for which the data could have been produced, given the bound on the residual: the
    analogue, for a family affine in :math:`\\lambda` and a box on the residual vector, of
    the feasible systems set of set-membership identification (Milanese and Novara 2004,
    Sec. 2, Def. 1, stated there for a nonparametric class and scalar outputs), a polytope
    computed exactly by linear inequalities; the set of models consistent with the data and
    the noise bound of Alanwar et al. 2023 (Sec. II, eq. (12); their Lemma 2 gives an outer
    matrix zonotope for unknown coefficients that enter linearly, when the regressor
    matrix has full row rank). If the bound on the residual holds, the true value
    lies in the set (Milanese and Novara 2004, after Def. 1); an empty set invalidates the
    model or the bound (their text around Def. 2).

A guarantee about :math:`\\lambda` is never a probability over the data: a Bayesian posterior
over :math:`\\lambda` is a different kind of statement and must never be stored as
:attr:`~ddma.core.Guarantee.confidence` (wave 6 adds that kind of statement; the prior
already has a slot on :class:`~ddma.core.UnknownConstants`). Learning :math:`\\lambda` while
the system runs belongs to data that keeps arriving (requirement 12, CR-11).

Methods refuse a :class:`ParametricSystem` itself unless their :class:`~ddma.core.Scope` says
``constants="any"`` (the attribute ``unknown_constants`` is True); give them
:meth:`~ParametricSystem.as_disturbance`, :meth:`~ParametricSystem.at` or
:meth:`~ParametricSystem.augmented` instead. Design new (CR-4, 14 Dec 2026).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from types import MappingProxyType
from typing import Any

import numpy as np

from ..bound.sampling import UnknownConstants
from ..geometry.sets import Box
from .timedomain import ContinuousTime, DiscreteTime, Uncertainty

__all__ = [
    "ConstantPieces",
    "ConstantScope",
    "ConsistentConstants",
    "ParametricSystem",
    "consistent_constants",
    "constant_scopes",
    "for_each_piece",
    "register_constant_scope",
    "split_box",
]

# --------------------------------------------------------------------------- scopes
_SCOPES: dict[str, str] = {
    "varying": "every value sequence in the support: the constant is treated as a "
    "disturbance, so the claim holds even if it changed at every step (and so for every "
    "fixed value)",
    "every_value": "every fixed value of the constant in the support (one value for the whole run)",
    "data_value": "only the one value the constant took when the data were drawn; nothing "
    "is claimed for other values",
}


def constant_scopes() -> Mapping[str, str]:
    """The registered constant scopes (read-only view): name -> what a guarantee with that
    scope covers. Extend with :func:`register_constant_scope` (wave 6: a Bayesian
    statement over the constant is a new kind of statement, not a scope)."""
    return MappingProxyType(_SCOPES)


def register_constant_scope(name: str, description: str, *, replace_existing: bool = False):
    """Add a constant scope (open registry). Returns ``name``."""
    if name in _SCOPES and not replace_existing:
        raise ValueError(f"constant scope {name!r} is already registered")
    _SCOPES[name] = str(description)
    return name


def _describe_set(s) -> str:
    lo, hi = getattr(s, "lo", None), getattr(s, "hi", None)
    if lo is not None and hi is not None:
        return " x ".join(f"[{a:g}, {b:g}]" for a, b in zip(np.ravel(lo), np.ravel(hi)))
    return type(s).__name__


@dataclass(frozen=True, eq=False)
class ConstantScope:
    """For which values of the unknown constants :math:`\\lambda` a guarantee holds.

    - ``kind``: a key of :func:`constant_scopes`: ``"varying"`` (use (a): :math:`\\lambda`
      treated as a disturbance on ``support``), ``"every_value"`` (every fixed
      :math:`\\lambda` in ``support``), ``"data_value"`` (the value the data came from).
    - ``support``: the set :math:`\\Lambda'` the claim covers.
    - ``names``: labels of the coordinates of :math:`\\lambda`.
    - ``basis``: a :class:`~ddma.core.Guarantee` that the true value lies in ``support``
      when ``support`` was shrunk from data (use (c), :meth:`ConsistentConstants.guarantee`);
      ``None`` when ``support`` was given.
    - ``note``: free text.
    """

    kind: str
    support: Any = None
    names: tuple = ()
    basis: Any = None
    note: str = ""

    def __post_init__(self):
        if self.kind not in _SCOPES:
            raise ValueError(f"unknown constant scope {self.kind!r}; registered: {sorted(_SCOPES)}")
        object.__setattr__(self, "names", tuple(self.names))

    def describe(self) -> str:
        """A few words, e.g. ``"for every constant m in [1000, 1100]"``."""
        who = ", ".join(self.names) if self.names else "lambda"
        where = "" if self.support is None else f" in {_describe_set(self.support)}"
        if self.kind == "varying":
            text = f"for every constant {who}{where}, even varying (taken as a disturbance)"
        elif self.kind == "every_value":
            text = f"for every constant {who}{where}"
        elif self.kind == "data_value":
            text = f"for the value of {who} in the data only"
        else:
            text = f"constants {who}: {self.kind}{where}"
        if self.basis is not None:
            text += " (range from data)"
        return text

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        s = self.support
        return {
            "type": "constant_scope",
            "kind": self.kind,
            "support": s.to_dict() if hasattr(s, "to_dict") else None,
            "names": list(self.names),
            "from_data": self.basis is not None,
            "note": self.note,
        }


# --------------------------------------------------------------------------- helpers
def split_box(box: Box, cells) -> tuple:
    """The boxes of a uniform grid of ``cells`` per axis (an int, or one per axis) on
    ``box``, in C order (last axis fastest). Neighbouring pieces share their faces, so a
    value on a face lies in both; :meth:`ConstantPieces.for_value` takes the first."""
    lo, hi = np.asarray(box.lo, float), np.asarray(box.hi, float)
    n = lo.size
    c = np.broadcast_to(np.asarray(cells, int), (n,))
    if np.any(c < 1):
        raise ValueError("cells must be at least 1 per axis")
    edges = [np.linspace(lo[i], hi[i], int(c[i]) + 1) for i in range(n)]
    out = []
    for idx in np.ndindex(*(int(k) for k in c)):
        a = np.array([edges[i][j] for i, j in enumerate(idx)])
        b = np.array([edges[i][j + 1] for i, j in enumerate(idx)])
        out.append(Box(a, b))
    return tuple(out)


def _as_constants(constants) -> UnknownConstants:
    if isinstance(constants, UnknownConstants):
        return constants
    return UnknownConstants(support=constants)


def _product(a, b):
    """``a x b`` as a Box when both are boxes (or ``a`` is None), else a ProductSet."""
    if a is None:
        return b
    if isinstance(a, Box) and isinstance(b, Box):
        return Box(np.r_[a.lo, b.lo], np.r_[a.hi, b.hi])
    from ..geometry.products import product

    return product(a, b)


def _labels(names) -> tuple:
    if names is None:
        return ()
    if isinstance(names, str):
        return (names,)
    return tuple(names)


# --------------------------------------------------------------------------- the family
@dataclass(frozen=True, eq=False)
class ParametricSystem:
    """A family :math:`\\Sigma_\\lambda` of state-space systems, :math:`\\lambda \\in
    \\Lambda`, with one unknown member: :math:`x^+ = f(x, u, w, \\lambda)` in discrete time,
    :math:`\\dot x = f(x, u, w, \\lambda)` in continuous time.

    Parameters
    ----------
    dynamics : callable ``f(x, u, w, lam)`` on rows: ``x`` (k, n_x), ``u`` (k, n_u), ``w``
        (k, n_w), ``lam`` (k, n_lambda); returns (k, n_x) (the successor in discrete time,
        the vector field in continuous time).
    state_space, input_space : Euclidean sets.
    constants : :class:`~ddma.core.UnknownConstants`, or a set taken as its support
        :math:`\\Lambda` (a :class:`~ddma.core.Box` for :meth:`split`).
    disturbance, n_w, time, output_space, output_map, initial, measurement_noise, name,
    state_names, input_names, disturbance_names : as on
        :class:`~ddma.core.DiscreteTimeSystem`.
    constant_names : labels of the coordinates of :math:`\\lambda` (default: the names of
        ``constants``).

    The attribute ``unknown_constants`` is True: a method whose
    :class:`~ddma.core.Scope` says ``constants="none"`` (the default) refuses the family.
    """

    dynamics: Callable = None
    state_space: Any = None
    input_space: Any = None
    constants: Any = None
    disturbance: Any = None
    n_w: int | None = None
    time: Any = field(default_factory=DiscreteTime)
    output_space: Any = None
    output_map: Callable | None = None
    initial: Any = None
    measurement_noise: Any = None
    name: str = ""
    state_names: tuple = ()
    input_names: tuple = ()
    disturbance_names: tuple = ()
    constant_names: tuple = ()

    #: marks a family with unknown constants for :class:`~ddma.core.Scope`
    unknown_constants = True

    def __post_init__(self):
        if not callable(self.dynamics):
            raise TypeError("dynamics must be callable f(x, u, w, lam)")
        if not isinstance(self.time, (DiscreteTime, ContinuousTime)):
            raise TypeError("time must be DiscreteTime or ContinuousTime")
        c = _as_constants(self.constants)
        if c.support is None or getattr(c.support, "dim", None) is None:
            raise ValueError("the constants need a Euclidean support set Lambda")
        object.__setattr__(self, "constants", c)
        names = _labels(self.constant_names) or _labels(c.names)
        object.__setattr__(self, "constant_names", names)
        for k in ("state_names", "input_names", "disturbance_names"):
            object.__setattr__(self, k, _labels(getattr(self, k)))
        if self.disturbance is not None and not isinstance(self.disturbance, Uncertainty):
            object.__setattr__(self, "disturbance", Uncertainty(support=self.disturbance))
        if self.n_w is None:
            sup = None if self.disturbance is None else self.disturbance.support
            object.__setattr__(self, "n_w", 0 if sup is None else int(sup.dim))
        if names and len(names) != self.n_lambda:
            raise ValueError(f"{len(names)} constant names for {self.n_lambda} constants")

    # -- sizes -----------------------------------------------------------------------------
    @property
    def n_x(self) -> int:
        """State dimension."""
        return int(self.state_space.dim)

    @property
    def n_u(self) -> int:
        """Input dimension."""
        return int(self.input_space.dim)

    @property
    def n_lambda(self) -> int:
        """Number of unknown constants."""
        return int(self.constants.support.dim)

    @property
    def support(self):
        """The set :math:`\\Lambda`."""
        return self.constants.support

    @property
    def discrete(self) -> bool:
        """True in discrete time."""
        return isinstance(self.time, DiscreteTime)

    # -- members and views -----------------------------------------------------------------
    def _common(self, **over) -> dict:
        kw = dict(
            state_space=self.state_space,
            input_space=self.input_space,
            output_space=self.output_space,
            initial=self.initial,
            time=self.time,
            measurement_noise=self.measurement_noise,
            output_map=self.output_map,
            name=self.name,
            state_names=self.state_names,
            input_names=self.input_names,
            disturbance_names=self.disturbance_names,
        )
        kw.update(over)
        return kw

    def _record(self, f, **kw):
        from .statespace import ContinuousTimeSystem, DiscreteTimeSystem

        if self.discrete:
            return DiscreteTimeSystem(f, **kw)
        return ContinuousTimeSystem(f, **kw)

    def at(self, value):
        """The member :math:`\\Sigma_\\lambda` for one value :math:`\\lambda`: a
        :class:`~ddma.core.DiscreteTimeSystem` or :class:`~ddma.core.ContinuousTimeSystem`.
        Raises if the value is not in :math:`\\Lambda`."""
        lam = np.asarray(value, float).reshape(-1)
        if lam.size != self.n_lambda:
            raise ValueError(f"expected {self.n_lambda} constant(s), got {lam.size}")
        if not bool(np.all(self.support.contains(lam))):
            raise ValueError(f"the value {lam} is not in the support of the constants")
        f = self.dynamics

        def member(x, u, w):
            return f(x, u, w, np.broadcast_to(lam, (x.shape[0], lam.size)))

        name = self.name or "member"
        return self._record(
            member,
            **self._common(
                disturbance=self.disturbance,
                n_w=self.n_w,
                name=f"{name} at {self._value_text(lam)}",
            ),
        )

    def _lambda_names(self) -> tuple:
        return self.constant_names or tuple(f"lambda_{i + 1}" for i in range(self.n_lambda))

    def _inside(self, support) -> None:
        """Raise if a box ``support`` is not inside a box Lambda (other sets are not
        checked)."""
        S = self.support
        lo, hi = getattr(support, "lo", None), getattr(support, "hi", None)
        if lo is None or not isinstance(S, Box):
            return
        if np.any(np.asarray(lo) < S.lo) or np.any(np.asarray(hi) > S.hi):
            raise ValueError(
                f"the range {_describe_set(support)} is not inside the support "
                f"{_describe_set(S)} of the constants"
            )

    def _value_text(self, lam) -> str:
        names = self._lambda_names()
        return ", ".join(f"{n} = {v:g}" for n, v in zip(names, lam))

    def as_disturbance(self, support=None):
        """Use (a): the ordinary system with disturbance :math:`(w, \\lambda) \\in W \\times
        \\Lambda'` (``support`` :math:`\\Lambda'`, default :math:`\\Lambda`), whose
        dynamics read the last ``n_lambda`` disturbance coordinates as :math:`\\lambda`.

        Every behaviour of every member :math:`\\Sigma_\\lambda`, :math:`\\lambda \\in
        \\Lambda'`, is a behaviour of this system (the constant sequence
        :math:`\\lambda_k = \\lambda` is one of its disturbance sequences), so a result that
        holds for all of its disturbances holds for every member [elementary]. The
        disturbance has no law (only a support): a law on :math:`w` says nothing about
        :math:`\\lambda`. Attach :meth:`scope` ``("varying", support)`` to a guarantee
        computed on it, or use :func:`for_each_piece`, which does.
        """
        S = self.support if support is None else support
        self._inside(S)
        W = None if self.disturbance is None else self.disturbance.support
        if self.n_w and W is None:
            raise ValueError("the disturbance has no support set to combine with Lambda'")
        f, n_w = self.dynamics, self.n_w

        def joint(x, u, w):
            return f(x, u, w[:, :n_w], w[:, n_w:])

        w_names = self.disturbance_names or tuple(f"w_{i + 1}" for i in range(n_w))
        d_names = w_names + self._lambda_names()
        return self._record(
            joint,
            **self._common(
                disturbance=Uncertainty(support=_product(W, S)),
                n_w=n_w + self.n_lambda,
                name=f"{self.name or 'family'} (constants as disturbance)",
                disturbance_names=d_names,
            ),
        )

    def augmented(self, support=None):
        """The family as one ordinary system on :math:`(x, \\lambda)`, with
        :math:`\\lambda^+ = \\lambda` (discrete time) or :math:`\\dot\\lambda = 0`
        (continuous time), state space :math:`X \\times \\Lambda'`, initial set
        :math:`X_0 \\times \\Lambda'`, and the output map of the family on :math:`x` alone,
        so :math:`\\lambda` is a state coordinate the controller does not measure.

        Its runs from :math:`(x_0, \\lambda)` are the runs of :math:`\\Sigma_\\lambda` from
        :math:`x_0`, with :math:`\\lambda` appended [elementary]. A method whose guarantee is
        about the full state (``outputs="state"``) refuses it, since the output is not the
        state; controllers that see only outputs (requirement 1, CR-6) can use it for "one
        controller for every value, without knowing it". The usual state augmentation for
        unknown parameters, recorded here as the room CR-4 leaves for CR-6.
        """
        S = self.support if support is None else support
        self._inside(S)
        f, n_x = self.dynamics, self.n_x
        h = self.output_map

        if self.discrete:

            def g(z, u, w):
                return np.hstack([f(z[:, :n_x], u, w, z[:, n_x:]), z[:, n_x:]])

        else:

            def g(z, u, w):
                return np.hstack([f(z[:, :n_x], u, w, z[:, n_x:]), np.zeros_like(z[:, n_x:])])

        def out(z):
            zz = np.asarray(z, float)
            x = zz[..., :n_x]
            return x if h is None else h(x)

        X0 = self.state_space if self.initial is None else self.initial
        Y = self.state_space if self.output_space is None else self.output_space
        x_names = self.state_names or tuple(f"x_{i + 1}" for i in range(n_x))
        names = x_names + self._lambda_names()
        return self._record(
            g,
            **self._common(
                state_space=_product(self.state_space, S),
                initial=_product(X0, S),
                output_space=Y,
                output_map=out,
                disturbance=self.disturbance,
                n_w=self.n_w,
                name=f"{self.name or 'family'} (constants in the state, not measured)",
                state_names=names,
            ),
        )

    def split(self, cells) -> tuple:
        """Pieces of :math:`\\Lambda` (a box) on a uniform grid of ``cells`` per axis
        (:func:`split_box`)."""
        if not isinstance(self.support, Box):
            raise TypeError("split needs a Box support; give the pieces yourself")
        return split_box(self.support, cells)

    def scope(self, kind: str, support=None, basis=None, note: str = "") -> ConstantScope:
        """A :class:`ConstantScope` for this family's constants."""
        return ConstantScope(
            kind,
            self.support if support is None else support,
            names=self.constant_names,
            basis=basis,
            note=note,
        )

    def sample_transitions(self, rng, n: int, value, *, states=None, inputs=None):
        """``n`` transitions of the member :math:`\\Sigma_\\lambda` for one value
        :math:`\\lambda` (discrete time only): one value for the whole data set, as the
        definition of an unknown constant asks. The record's
        :attr:`~ddma.core.Sampling.constants` holds :math:`\\Lambda` (and the prior), not
        the value, which a learner must not read."""
        if not self.discrete:
            raise TypeError("sample_transitions needs discrete time; discretize a member first")
        data = self.at(value).sample_transitions(rng, n, states=states, inputs=inputs)
        sampling = replace(
            data.sampling,
            constants=self.constants,
            source=f"{self.name or 'family'}.sample_transitions (one unknown value)",
        )
        return data.with_sampling(sampling)

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        sp = self.state_space
        return {
            "type": "parametric_system",
            "name": self.name,
            "time": self.time.to_dict() if hasattr(self.time, "to_dict") else None,
            "n_x": self.n_x,
            "n_u": self.n_u,
            "n_w": self.n_w,
            "n_lambda": self.n_lambda,
            "state_space": sp.to_dict() if hasattr(sp, "to_dict") else None,
            "constants": self.constants.to_dict(),
            "constant_names": list(self.constant_names),
        }


# --------------------------------------------------------------------------- use (b)
@dataclass(frozen=True, eq=False)
class ConstantPieces:
    """One result per piece :math:`\\Lambda_i` of the constants (use (b),
    :func:`for_each_piece`).

    - ``pieces``: the sets :math:`\\Lambda_i`;
    - ``results``: what ``solve`` returned for each piece;
    - ``guarantees``: each piece's guarantee with its :class:`ConstantScope`
      (``"every_value"`` on :math:`\\Lambda_i`), or None where ``solve`` gave none.
    """

    family: ParametricSystem
    pieces: tuple
    results: tuple
    guarantees: tuple

    def index_of(self, value) -> int | None:
        """The first piece that contains ``value``, or None."""
        lam = np.asarray(value, float).reshape(-1)
        for i, p in enumerate(self.pieces):
            if bool(np.all(p.contains(lam))):
                return i
        return None

    def for_value(self, value):
        """The result and guarantee for a value of :math:`\\lambda` known before the run:
        those of the first piece that contains it. Raises if no piece does."""
        i = self.index_of(value)
        if i is None:
            raise ValueError(f"no piece contains the value {np.ravel(value)}")
        return self.results[i], self.guarantees[i]

    def __len__(self) -> int:
        return len(self.pieces)


def _guarantee_of(result):
    g = getattr(result, "guarantee", None)
    return g() if callable(g) else g


def for_each_piece(
    family: ParametricSystem,
    pieces,
    solve: Callable,
    *,
    basis=None,
    note: str = "",
) -> ConstantPieces:
    """Use (b): run ``solve(system)`` on :meth:`ParametricSystem.as_disturbance` of each
    piece :math:`\\Lambda_i` (``pieces``: a sequence of sets, or an int / per-axis counts
    for :meth:`ParametricSystem.split`), and record each result's guarantee with the
    scope "for every constant in :math:`\\Lambda_i`".

    ``solve`` returns a result with a ``guarantee`` (an attribute, a property or a
    method), or a pair ``(result, guarantee)``. The scoped guarantee is the result's
    guarantee with :attr:`~ddma.core.Guarantee.constant_scope` set; when ``basis`` (a
    guarantee that the true value lies in the pieces, from :func:`consistent_constants`) is
    given it is added to ``depends_on``; ``note`` goes on each scope (say there if the
    basis is about other coordinates of the constants, such as :math:`1/m` for a mass).

    Why the scope is sound: a guarantee for the system with :math:`\\lambda` as a
    disturbance on :math:`\\Lambda_i` holds for every member :math:`\\Sigma_\\lambda`,
    :math:`\\lambda \\in \\Lambda_i` (:meth:`ParametricSystem.as_disturbance`)
    [elementary]. With finer pieces the results can only use less adversarial freedom; they
    are still robust within a piece.
    """
    if callable(getattr(pieces, "contains", None)):
        pieces = (pieces,)  # one set
    elif isinstance(pieces, (int, np.integer)) or (
        np.ndim(pieces) == 1
        and len(pieces)
        and all(isinstance(p, (int, np.integer)) for p in np.asarray(pieces, dtype=object))
    ):
        pieces = family.split(np.asarray(pieces, int))
    from ..guarantee.guarantees import Guarantee

    pieces = tuple(pieces)
    results, guarantees = [], []
    for p in pieces:
        out = solve(family.as_disturbance(p))
        if (
            isinstance(out, tuple)
            and len(out) == 2
            and (out[1] is None or isinstance(out[1], Guarantee))
        ):
            res, g = out
        else:
            res, g = out, _guarantee_of(out)
        results.append(res)
        if g is None:
            guarantees.append(None)
            continue
        sc = family.scope("every_value", p, basis=basis, note=note)
        dep = g.depends_on + ((basis,) if basis is not None else ())
        guarantees.append(replace(g, constant_scope=sc, depends_on=dep))
    return ConstantPieces(family, pieces, tuple(results), tuple(guarantees))


# --------------------------------------------------------------------------- use (c)
SET_MEMBERSHIP_SOURCE = ("milanese2004set", "Sec. 2, Defs. 1-2 (feasible systems set)")
CONSISTENT_MODELS_SOURCE = ("alanwar2023datadriven", "Sec. II, eq. (12); Lemma 2")


@dataclass(frozen=True, eq=False)
class ConsistentConstants:
    """The values of :math:`\\lambda` consistent with the data (use (c),
    :func:`consistent_constants`).

    - ``polytope``: :math:`\\Lambda_D = \\{\\lambda \\in \\Lambda : r_i - G_i \\lambda \\in E
      \\text{ for every data point } i\\}`, a :class:`~ddma.core.Polytope`;
    - ``box``: its box hull (None when empty);
    - ``empty``: True when no value fits: the model, the residual bound or the data are
      wrong (Milanese and Novara 2004, Sec. 2, the text around Def. 2);
    - ``n_points``: the number of data points used;
    - ``prior``: the prior of the input constants, kept unchanged (a set-membership step
      says nothing about probabilities).
    """

    polytope: Any
    box: Any
    empty: bool
    n_points: int
    names: tuple = ()
    prior: Any = None
    residual: Any = None

    def contains(self, value) -> bool:
        """True if ``value`` is consistent with the data."""
        return (not self.empty) and bool(self.polytope.contains(np.asarray(value, float)))

    def as_unknown_constants(self, *, hull: bool = True) -> UnknownConstants:
        """An :class:`~ddma.core.UnknownConstants` with the shrunk support: the box hull
        (default; what :meth:`ParametricSystem.split` needs) or the polytope."""
        if self.empty:
            raise ValueError("no value of the constants is consistent with the data")
        return UnknownConstants(
            support=self.box if hull else self.polytope,
            prior=self.prior,
            names=self.names,
            note=f"shrunk by set membership from {self.n_points} data points",
        )

    @cached_property
    def guarantee(self):
        """The true value lies in :attr:`polytope` (hence in :attr:`box`), provided the
        family contains the true system and every residual lies in the stated set
        (Milanese and Novara 2004, Sec. 2 after Def. 1: the true system lies in the feasible
        systems set if the prior assumptions hold; Alanwar et al. 2023, eq. (12) and
        Lemma 2 for coefficients that enter linearly). Deterministic: confidence 1. Raises
        when the set is empty: then the model or the residual bound is wrong, and nothing is
        guaranteed."""
        if self.empty:
            raise ValueError(
                "no value of the constants is consistent with the data: the model, the "
                "residual bound or the data are wrong (Milanese and Novara 2004, Sec. 2)"
            )
        from ..guarantee.guarantees import Assumption, Citation, ConstantsContained, Guarantee

        return Guarantee(
            ConstantsContained(self.polytope),
            assumptions=(
                Assumption(
                    "affine_in_constants",
                    "x+ = a(x, u) + G(x, u) lambda + e with the true lambda in Lambda",
                ),
                Assumption(
                    "residual_bounds",
                    "every residual e_i lies in the stated set E",
                    parameters={"residual": self.residual},
                ),
            ),
            sources=(Citation(*SET_MEMBERSHIP_SOURCE), Citation(*CONSISTENT_MODELS_SOURCE)),
            note="set of constants consistent with the data and the residual bound; "
            "exact linear inequalities for a family affine in the constants [elementary]",
        )


def _rows(a, k, n, what):
    m = np.asarray(a, float)
    if m.ndim == 1 and m.size == n:
        m = np.broadcast_to(m, (k, n))
    if m.shape != (k, n):
        raise ValueError(f"{what} must have shape {(k, n)}, got {m.shape}")
    return m


def consistent_constants(
    data,
    offset: Callable,
    gain: Callable,
    residual,
    constants,
) -> ConsistentConstants:
    """Use (c): shrink :math:`\\Lambda` to the values consistent with the data, for a
    family affine in the constants:

    .. math:: x^+ = a(x, u) + G(x, u)\\,\\lambda + e, \\qquad e \\in E,

    where ``offset`` :math:`a(x, u)` returns (k, n_x), ``gain`` :math:`G(x, u)` returns
    (k, n_x, n_lambda), ``residual`` :math:`E` is a :class:`~ddma.core.Box` (or anything
    with ``lo``/``hi``) holding every residual (for an additive disturbance :math:`E w`,
    the box hull of :math:`E\\,W` plus any measurement tolerance: a larger set keeps the
    true value, so a hull is sound [elementary]), and ``constants`` is the prior
    :class:`~ddma.core.UnknownConstants` or its support (a Box or a
    :class:`~ddma.core.Polytope`).

    With :math:`r_i = x_i^+ - a(x_i, u_i)`, the set is

    .. math:: \\Lambda_D = \\{\\lambda \\in \\Lambda : \\underline e \\le r_i - G_i\\lambda
       \\le \\overline e,\\ i = 1, \\dots, N\\},

    the analogue of the feasible systems set (Milanese and Novara 2004, Def. 1) for the
    family :math:`\\{f_\\lambda\\}`; it is a polytope, computed exactly (rows with an infinite
    bound are dropped). ``data`` is a :class:`~ddma.core.TransitionData` (exact states and
    successors) or a tuple ``(X, U, X_next)``. All rows must come from one run of one
    member (one value of :math:`\\lambda`), which is what makes them constrain one value.
    """
    from ..geometry.polytope import Polytope

    if isinstance(data, tuple):
        X, U, Xn = (np.asarray(a, float) for a in data)
    else:
        if data.states is None:
            raise ValueError("set membership needs exact states (the data have none)")
        sampling = getattr(data, "sampling", None)
        if sampling is not None and not sampling.exact_states:
            raise ValueError(
                "set membership here needs exact states and successors; the data were "
                "measured through noise (widen the residual box by the noise bound and pass "
                "the arrays as a tuple, if that bound is known)"
            )
        X, U, Xn = data.states, data.inputs, data.successors
    c = _as_constants(constants)
    S = c.support
    P0 = S if isinstance(S, Polytope) else Polytope.from_box(S)
    k, n = Xn.shape
    p = P0.dim
    r = Xn - _rows(offset(X, U), k, n, "offset(x, u)")
    G = np.asarray(gain(X, U), float)
    if G.shape == (k, n) and p == 1:
        G = G[:, :, None]
    if G.shape != (k, n, p):
        raise ValueError(f"gain(x, u) must have shape {(k, n, p)}, got {G.shape}")
    e_lo = np.broadcast_to(np.asarray(residual.lo, float), (n,))
    e_hi = np.broadcast_to(np.asarray(residual.hi, float), (n,))
    # r - G lam <= e_hi  <=>  -G lam <= e_hi - r ;  r - G lam >= e_lo  <=>  G lam <= r - e_lo
    Gf = G.reshape(k * n, p)
    rf = r.reshape(k * n)
    hi = np.tile(e_hi, k)
    lo = np.tile(e_lo, k)
    rows, rhs = [], []
    up = np.isfinite(hi)
    rows.append(-Gf[up])
    rhs.append(hi[up] - rf[up])
    dn = np.isfinite(lo)
    rows.append(Gf[dn])
    rhs.append(rf[dn] - lo[dn])
    H = np.vstack([P0.H] + rows)
    kk = np.concatenate([P0.k] + rhs)
    # rows with no dependence on lambda: 0 <= b, either always true (drop) or never (empty)
    zero = np.all(H == 0.0, axis=1)
    violated = bool(np.any(kk[zero] < -1e-12 * max(1.0, float(np.max(np.abs(kk), initial=1.0)))))
    H, kk = H[~zero], kk[~zero]
    P = Polytope(H, kk, P0.H_eq, P0.k_eq) if H.shape[0] else Polytope(P0.H, P0.k, P0.H_eq, P0.k_eq)
    empty = violated or P.is_empty()
    box = None if empty else P.box_hull()
    return ConsistentConstants(
        polytope=Polytope.empty(p) if empty else P,
        box=box,
        empty=empty,
        n_points=int(k),
        names=tuple(c.names),
        prior=c.prior,
        residual=residual,
    )
