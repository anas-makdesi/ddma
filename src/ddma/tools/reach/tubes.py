"""Grid-free reach tubes of continuous-time linear systems from CORA and JuliaReach.

Here the tools do what they are built for: one reachability run of the whole system over
the whole horizon, with no grid. For

.. math::

    \\dot x(t) = A x(t) + B u(t), \\qquad y(t) = C x(t) + D u(t),
    \\qquad x(0) \\in X_0, \\; u(t) \\in U \\text{ for all } t,

with boxes :math:`X_0` and :math:`U` and the input free to vary in time (the "F" instances of
the ARCH-COMP linear category, [althoff2018archcomp]), each tool returns a **tube**: a
sequence of sets :math:`\\hat Y_k` with time intervals :math:`[t_k, t_{k+1}]` covering
:math:`[0, T]`, each containing every output :math:`C x(t)` for :math:`t` in its interval.
ddma keeps, per set, the interval bounds of each output (exact for the tools' sets in the
output directions: support functions), as an :class:`OutputTube`.

- **CORA** (``cora_linear_tube``): ``linearSys`` ``reach`` with ``linAlg = "adaptive"``, the
  automated tuning of [wetzlinger2023fully], Alg. 2 (Sec. IV-B): time step, truncation order
  and zonotope order are chosen so that the Hausdorff distance between the outer
  approximation and the exact reachable set stays below a bound. CORA reads ``error`` as the
  bound in the OUTPUT space: it divides it by :math:`\\|C\\|_2` and tunes the state sets
  to that (``priv_reach_adaptive``, after their Prop. 5 / Eq. (44)). Output sets ``C x`` are
  computed by CORA; ddma takes their interval hulls.
- **JuliaReach** (``juliareach_linear_tube``): ``LGG09``, the support-function algorithm of
  [leguernic2010reachability] in ReachabilityAnalysis.jl, with the output rows
  :math:`\\pm C_i` as template directions, step ``delta`` and the tool's default
  discretisation for dense time (``Forward``); the values are the support functions of the
  flowpipe's sets in those directions.

Both methods are sound over-approximations by their published results (see
:func:`tube_assumption`); ddma uses the tools' output as returned (assumption
``outside_tool_reachability``, certified, with the remaining trust stated).
:meth:`OutputTube.at_instants` turns a tube into bounds at sampling instants (the hull of
every set whose time interval contains the instant), so a tube answers the comparison's
``output_verification`` task; as the tube covers every time and every input signal in
:math:`U`, those bounds contain the sampled system's range [elementary: a zero-order-hold
input is one of the signals, and every instant lies in some interval], and a tube inside the
safe set proves the continuous-time instance.

Transport: CORA through MATLAB (the Engine for Python, else ``matlab -batch``, as
:class:`~ddma.tools.reach.CORAOracle`; on GitHub Actions through ddma's file protocol,
``.github/scripts/cora_tube_roundtrip.py``), JuliaReach through one ``julia`` run of the
shipped script ``julia/ddma_linear_tube.jl``. Every run is one JSON request and one JSON
answer; a ``session`` object (``tube(request) -> answer``) replaces the transport in tests
and in the roundtrip.
"""

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from importlib import resources

import numpy as np

from ...core import Assumption, Citation

__all__ = [
    "OutputTube",
    "linear_tube_request",
    "cora_linear_tube",
    "juliareach_linear_tube",
    "tube_session",
    "TubeError",
    "CORA_TUBE_SOURCES",
    "JULIAREACH_TUBE_SOURCES",
]

CORA_TUBE_SOURCES = (
    Citation("althoff2015introduction", "the CORA toolbox (toolbox paper)"),
    Citation("wetzlinger2023fully", "Alg. 2, Sec. IV-B (automated tuning); Prop. 5 (outputs)"),
)
JULIAREACH_TUBE_SOURCES = (
    Citation("bogomolov2019juliareach", "the JuliaReach toolbox (toolbox paper)"),
    Citation("leguernic2010reachability", "support-function algorithm (LGG09)"),
)
#: CORA options of ddma's default: CORA's automated tuning (the error is set per run)
CORA_DEFAULT = {"linAlg": "adaptive"}
#: JuliaReach options of ddma's default (``delta`` is set per run)
JULIAREACH_DEFAULT = {"sparse": False, "cache": True}
#: relative tolerance when matching instants to the tube's time intervals and when checking
#: that the intervals cover the horizon
TIME_TOL = 1e-9


class TubeError(RuntimeError):
    """The tool failed or its answer is not a tube over the requested horizon."""


@dataclass(frozen=True)
class OutputTube:
    """Output bounds on consecutive time intervals.

    ``t0``, ``t1`` (``(K,)``): the time interval of each set; ``lo``, ``hi`` (``(K, p)``):
    every output at every time in ``[t0[k], t1[k]]`` lies in ``[lo[k], hi[k]]`` (as computed
    by ``tool``). ``info``: the tool's version, settings and run time.
    """

    t0: np.ndarray
    t1: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    tool: str = ""
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        for name in ("t0", "t1", "lo", "hi"):
            object.__setattr__(self, name, np.asarray(getattr(self, name), float))
        if self.t0.size == 0 or self.lo.size == 0 or self.lo.size % len(self.t0):
            raise TubeError("a tube needs one time interval per set and at least one set")
        object.__setattr__(self, "lo", np.atleast_2d(self.lo).reshape(len(self.t0), -1))
        object.__setattr__(self, "hi", np.atleast_2d(self.hi).reshape(len(self.t0), -1))
        if not (len(self.t0) == len(self.t1) == len(self.lo) == len(self.hi)) or not len(self.t0):
            raise TubeError("a tube needs one time interval per set and at least one set")
        if np.any(self.t1 < self.t0) or np.any(np.diff(self.t0) < 0):
            raise TubeError("the time intervals must be ordered")
        if self.lo.shape != self.hi.shape:
            raise TubeError("lower and upper bounds differ in shape")
        if not (np.all(np.isfinite(self.lo)) and np.all(np.isfinite(self.hi))):
            raise TubeError("the tool returned non-finite bounds")
        if np.any(self.lo > self.hi):
            raise TubeError("the tool returned an empty interval")

    @property
    def n_sets(self) -> int:
        """Number of sets (time intervals) in the tube."""
        return len(self.t0)

    def covers(self, T: float) -> bool:
        """True when the intervals cover ``[0, T]`` without gaps (tolerance
        :data:`TIME_TOL` relative to ``T``)."""
        tol = TIME_TOL * max(1.0, abs(T))
        reach = np.maximum.accumulate(self.t1)  # intervals may overlap
        gaps = self.t0[1:] > reach[:-1] + tol
        return bool(self.t0[0] <= tol and reach[-1] >= T - tol and not np.any(gaps))

    def at_instants(self, times):
        """``(lo, hi)`` of shape ``(len(times), p)``: at each instant, the hull of the bounds
        of every set whose interval contains it (within :data:`TIME_TOL`; taking more sets is
        never unsound). Raises :class:`TubeError` if an instant lies in no interval."""
        times = np.asarray(times, float).reshape(-1)
        tol = TIME_TOL * max(1.0, float(np.max(np.abs(times))) if times.size else 1.0)
        p = self.lo.shape[1]
        lo, hi = np.empty((len(times), p)), np.empty((len(times), p))
        last = np.searchsorted(self.t0, times + tol, side="right")
        if np.all(np.diff(self.t1) >= 0):
            # both ends ordered: the sets containing t are those from the first with
            # t1 >= t - tol to the last with t0 <= t + tol
            first = np.searchsorted(self.t1, times - tol, side="left")
            for j, (a, b) in enumerate(zip(first, last)):
                if b <= a:
                    raise TubeError(f"the tube does not cover the instant t = {times[j]:g}")
                lo[j] = self.lo[a:b].min(axis=0)
                hi[j] = self.hi[a:b].max(axis=0)
            return lo, hi
        for j, (t, b) in enumerate(zip(times, last)):  # overlapping intervals: a mask
            mask = self.t1[:b] >= t - tol
            if not mask.any():
                raise TubeError(f"the tube does not cover the instant t = {t:g}")
            lo[j] = self.lo[:b][mask].min(axis=0)
            hi[j] = self.hi[:b][mask].max(axis=0)
        return lo, hi

    def overall(self):
        """``(lo, hi)``: bounds over the whole tube (all times)."""
        return self.lo.min(axis=0), self.hi.max(axis=0)

    def plus_box(self, lo, hi) -> OutputTube:
        """The tube with the box ``[lo, hi]`` added to every set (e.g. ``D U``)."""
        return OutputTube(
            self.t0, self.t1, self.lo + np.asarray(lo), self.hi + np.asarray(hi),
            self.tool, dict(self.info),
        )  # fmt: skip


def _box(S, n, name):
    lo, hi = (S.lo, S.hi) if hasattr(S, "lo") else S
    lo, hi = np.asarray(lo, float).reshape(-1), np.asarray(hi, float).reshape(-1)
    if lo.shape != (n,) or hi.shape != (n,):
        raise ValueError(f"{name} needs {n} bounds")
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))) or np.any(lo > hi):
        raise ValueError(f"{name} must be a bounded nonempty box")
    return lo, hi


def linear_tube_request(A, B, C, X0, U, T: float, options: dict) -> dict:
    """The JSON request both tool scripts read: matrices as row-major lists, boxes as
    bounds, the horizon ``T`` and the tool options. ``D`` is not sent: ddma adds
    :math:`D U` itself (:func:`_with_feedthrough`)."""
    A = np.atleast_2d(np.asarray(A, float))
    n = A.shape[0]
    B = np.asarray(B, float).reshape(n, -1)
    C = np.atleast_2d(np.asarray(C, float))
    if A.shape != (n, n) or C.shape[1] != n:
        raise ValueError("A must be n x n and C p x n")
    if not float(T) > 0:
        raise ValueError("the horizon T must be positive")
    x0lo, x0hi = _box(X0, n, "X0")
    ulo, uhi = _box(U, B.shape[1], "U")
    return {
        "n": n, "m": B.shape[1], "p": C.shape[0], "T": float(T),
        "A": A.ravel().tolist(), "B": B.ravel().tolist(), "C": C.ravel().tolist(),
        "x0lo": x0lo.tolist(), "x0hi": x0hi.tolist(),
        "ulo": ulo.tolist(), "uhi": uhi.tolist(),
        "options": dict(options),
    }  # fmt: skip


def parse_answer(answer: dict, p: int, T: float, tool: str) -> OutputTube:
    """The :class:`OutputTube` of a tool's JSON answer (``t0``, ``t1``, row-major ``lo``,
    ``hi``; ``ok`` false or ``msg`` with an error raises), checked to cover ``[0, T]``."""
    if not answer.get("ok", False):
        raise TubeError(f"{tool} failed: {answer.get('msg', '?')}")
    try:
        t0 = np.asarray(answer["t0"], float).reshape(-1)
        k = len(t0)
        arrays = [np.asarray(answer[key], float).reshape(-1) for key in ("t1", "lo", "hi")]
    except (KeyError, TypeError, ValueError) as err:
        raise TubeError(f"{tool}'s answer is malformed: {err}") from err
    if k == 0 or arrays[0].size != k or arrays[1].size != k * p or arrays[2].size != k * p:
        raise TubeError(f"{tool}'s answer has {k} time intervals and bounds of the wrong size")
    tube = OutputTube(
        t0,
        arrays[0],
        arrays[1].reshape(k, p),
        arrays[2].reshape(k, p),
        tool,
        {
            "version": str(answer.get("version", "?")),
            "time_s": float(answer.get("time", float("nan"))),
            **({"msg": answer["msg"]} if answer.get("msg") else {}),
        },
    )
    if not tube.covers(T):
        raise TubeError(
            f"{tool}'s tube covers [{tube.t0[0]:g}, {tube.t1[-1]:g}] with gaps or short of "
            f"[0, {T:g}]"
        )
    return tube


def _with_feedthrough(tube: OutputTube, D, U) -> OutputTube:
    if D is None:
        return tube
    D = np.atleast_2d(np.asarray(D, float))
    if not np.any(D):
        return tube
    ulo, uhi = _box(U, D.shape[1], "U")
    c, r = D @ ((ulo + uhi) / 2), np.abs(D) @ ((uhi - ulo) / 2)
    return tube.plus_box(c - r, c + r)


# ----------------------------------------------------------------------------- sessions

_OVERRIDE: dict = {}


@contextlib.contextmanager
def tube_session(tool: str, session):
    """Within the block, every tube of ``tool`` (``"cora"`` or ``"juliareach"``) is asked
    from ``session`` (an object with ``tube(request) -> answer``), e.g. a recorded answer
    on GitHub Actions or a stand-in in tests; the comparison methods then count the tool as
    available."""
    old = _OVERRIDE.get(tool)
    _OVERRIDE[tool] = session
    try:
        yield session
    finally:
        if old is None:
            _OVERRIDE.pop(tool, None)
        else:
            _OVERRIDE[tool] = old


def session_override(tool: str):
    """The session set by :func:`tube_session` for ``tool``, or None."""
    return _OVERRIDE.get(tool)


def _quote(path: str) -> str:
    return "'" + str(path).replace("'", "''") + "'"


class CORATubeSession:
    """Runs ``ddma_cora_linear_tube`` in MATLAB (the Engine for Python, else
    ``matlab -batch``) on a request file."""

    def tube(self, request: dict) -> dict:
        """The answer of CORA to ``request``."""
        from . import cora as _cora

        backend = _cora._backend()
        if backend is None:
            raise TubeError("MATLAB with CORA not found (see ddma.tools.reach.cora)")
        with tempfile.TemporaryDirectory() as d:
            fin, fout = os.path.join(d, "in.json"), os.path.join(d, "out.json")
            with open(fin, "w") as fh:
                json.dump(request, fh)
            try:
                if backend == "engine":
                    _cora._engine().ddma_cora_linear_tube(fin, fout, nargout=0)
                else:
                    r = _cora._batch(f"ddma_cora_linear_tube({_quote(fin)}, {_quote(fout)})")
                    if r.returncode != 0 or not os.path.exists(fout):
                        raise TubeError(f"MATLAB failed:\n{(r.stdout + r.stderr)[-3000:]}")
            except TubeError:
                raise
            except Exception as err:  # engine errors, timeouts
                raise TubeError(f"MATLAB failed: {err}") from err
            with open(fout) as fh:
                return json.load(fh)


class JuliaTubeSession:
    """Runs the shipped script ``julia/ddma_linear_tube.jl`` on a request file (one Julia
    start per tube)."""

    def __init__(self, timeout: float = 7200):
        self.timeout = float(timeout)

    def tube(self, request: dict) -> dict:
        """The answer of JuliaReach to ``request``."""
        from . import juliareach as _jl

        exe = _jl._julia()
        if exe is None:
            raise TubeError("no Julia executable found (install Julia or set DDMA_JULIA)")
        script = str(resources.files("ddma.tools.reach") / "julia" / "ddma_linear_tube.jl")
        with tempfile.TemporaryDirectory() as d:
            fin, fout = os.path.join(d, "in.json"), os.path.join(d, "out.json")
            with open(fin, "w") as fh:
                json.dump(request, fh)
            try:
                r = subprocess.run(
                    [exe, "--startup-file=no", *_jl._project_args(), script, fin, fout],
                    capture_output=True, text=True, timeout=self.timeout,
                )  # fmt: skip
            except (OSError, subprocess.TimeoutExpired) as err:
                raise TubeError(f"Julia failed: {err}") from err
            if r.returncode != 0 or not os.path.exists(fout):
                raise TubeError(f"Julia failed:\n{(r.stdout + r.stderr)[-3000:]}")
            with open(fout) as fh:
                return json.load(fh)


def _session(tool: str, session):
    if session is not None:
        return session
    if tool in _OVERRIDE:
        return _OVERRIDE[tool]
    return CORATubeSession() if tool == "cora" else JuliaTubeSession()


# ----------------------------------------------------------------------------- the tubes


def cora_linear_tube(A, B, C, X0, U, T, *, error, D=None, options=None, session=None) -> OutputTube:
    """CORA's output tube of :math:`\\dot x = Ax + Bu`, :math:`y = Cx + Du` on ``[0, T]``
    from the box ``X0`` with time-varying inputs in the box ``U``.

    ``error``: the largest Hausdorff distance between CORA's outer approximation of the
    OUTPUT set and the exact one that the automated tuning keeps ([wetzlinger2023fully],
    Alg. 2; CORA scales it to the state space by :math:`1/\\|C\\|_2`); ``options``: other
    CORA ``options`` fields (default :data:`CORA_DEFAULT`); ``session``: the transport
    (default MATLAB, or the one set by :func:`tube_session`). The tube's sets are the
    interval hulls of CORA's time-interval output sets."""
    opts = {**CORA_DEFAULT, **(options or {})}
    if opts.get("linAlg") == "adaptive":
        if not float(error) > 0:
            raise ValueError("the adaptive algorithm needs a positive error")
        opts["error"] = float(error)
    req = linear_tube_request(A, B, C, X0, U, T, opts)
    ans = _session("cora", session).tube(req)
    tube = parse_answer(ans, req["p"], req["T"], "CORA")
    tube.info["options"] = opts
    return _with_feedthrough(tube, D, U)


def juliareach_linear_tube(
    A, B, C, X0, U, T, *, delta, D=None, options=None, session=None
) -> OutputTube:
    """JuliaReach's output tube (``LGG09`` with template directions :math:`\\pm C_i`) of
    :math:`\\dot x = Ax + Bu`, :math:`y = Cx + Du` on ``[0, T]`` from the box ``X0`` with
    time-varying inputs in the box ``U``.

    ``delta``: the time step; ``options``: ``sparse`` (sparse matrix exponential) and
    ``cache`` (defaults :data:`JULIAREACH_DEFAULT`); ``session``: the transport (default one
    ``julia`` run, or the one set by :func:`tube_session`). The tube's sets are the support
    functions of the flowpipe in the output directions."""
    if not float(delta) > 0:
        raise ValueError("the time step delta must be positive")
    opts = {**JULIAREACH_DEFAULT, **(options or {}), "delta": float(delta)}
    req = linear_tube_request(A, B, C, X0, U, T, opts)
    ans = _session("juliareach", session).tube(req)
    tube = parse_answer(ans, req["p"], req["T"], "JuliaReach")
    tube.info["options"] = opts
    return _with_feedthrough(tube, D, U)


#: the published soundness result of each tool's method, and the steps ddma found no
#: published statement for
SOUNDNESS = {
    "CORA": (
        "[wetzlinger2023fully], Secs. III-IV: the outer approximation contains the exact "
        "reachable set (Def. 7), with the error terms of Sec. IV-A and the tuning of Alg. 2; "
        "the uncertain input varies in time around a constant offset, and CORA moves the "
        "centre of U into that offset",
        (),
    ),
    "JuliaReach": (
        "[leguernic2010reachability], Thm. 1 (the sets Omega_i of Eqs. (2), (5) contain the "
        "reachable set on [i delta, (i+1) delta] for every input signal in U) and Prop. 4 / "
        "Alg. 1 (their support functions)",
        (
            "that ReachabilityAnalysis.jl's default discretisation (Forward) builds exactly the "
            "Omega_i of Thm. 1 (the tool documents it as its dense-time model)",
        ),
    ),
}


def tube_assumption(tool: str, options: dict) -> Assumption:
    """What a tube rests on: the tool's sound over-approximation (the published soundness
    result of its method, :data:`SOUNDNESS`), with the trust that remains stated: the
    matrices given to the tool are the model's, the tool's implementation and its
    floating-point rounding, and its output, which ddma uses as returned. Certified (a sound
    method, as ddma's own model-based methods), as for the successor oracles."""
    what = (
        "linearSys reach, automated tuning (linAlg adaptive), interval hulls of the "
        "time-interval output sets"
        if tool == "CORA"
        else "LGG09 support functions in the output directions, dense time (default "
        "discretisation Forward)"
    )
    sound, gaps = SOUNDNESS[tool]
    unsourced = (
        "; no published soundness statement found by ddma for: " + "; ".join(gaps) if gaps else ""
    )
    return Assumption(
        "outside_tool_reachability",
        statement=(
            f"{tool}: {what}; on each of its time intervals the tube contains y(t) of "
            "x' = A x + B u, y = C x for every x(0) in X0 and every input signal with values "
            "in U (time-varying inputs, as in the ARCH-COMP linear 'F' instances). Sound by "
            f"the method's published result: {sound}{unsourced}. Trusted: the matrices given "
            "to the tool are the model's (sent by ddma from the entry), the tool's "
            "implementation and its floating-point rounding, and its output, which ddma uses "
            "as returned (no recomputation)"
        ),
        parameters={"tool": tool, **dict(options)},
        certified=True,
        source=(CORA_TUBE_SOURCES if tool == "CORA" else JULIAREACH_TUBE_SOURCES)[1],
    )
