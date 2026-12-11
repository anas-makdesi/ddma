"""CORA (MATLAB) reachability of nonlinear systems as a successor oracle.

[althoff2015introduction] describe the CORA toolbox. Its default method for nonlinear
continuous-time systems (``nonlinearSys``, algorithm ``"lin"``) is conservative
linearization: the system is linearised around the current set, the linearization error is
enclosed by a Lagrange remainder and added as an extra uncertain input
([althoff2008reachability]); ddma's default is that algorithm with fixed settings (time step
tau/10, 4 Taylor terms, zonotope order 50, tensor order 2). ``"lin-adaptive"`` tunes time
step, Taylor order and zonotope order itself ([wetzlinger2021adaptive]), but in ddma's CI
CORA v2026.1.0 stopped with an error on the linear test system and on the bicycle (after the
warning "Check computation for order of abstraction error"; probably components whose
linearization error is zero), so it is not the default.

Inputs are time-varying uncertain inputs in CORA; the source of the method assumes input
signals that are Lipschitz continuous in time with values in the input set
([althoff2008reachability], Sec. II), so ddma states the disturbance coverage that way
(constant disturbances, as in ddma's sampled systems, are included).

ddma talks to MATLAB through the MATLAB Engine for Python (``pip install matlabengine`` of
the version matching the MATLAB release; one MATLAB session for all oracles) or, when the
engine is missing, by running ``matlab -batch`` once per batch of cells (``DDMA_MATLAB``
names the command, e.g. ``matlab-batch`` on GitHub Actions; slower: MATLAB starts and CORA
derives the vector field's derivatives on every call). CORA must be on the MATLAB path or in
the folder named by ``DDMA_CORA`` (added with ``genpath``). CORA needs the Symbolic Math
Toolbox for nonlinear systems.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from importlib import resources

import numpy as np

from ...core import Citation
from ._base import ToolOracle

__all__ = ["CORAOracle", "cora_available", "CORAError"]

SOURCES = (
    Citation("althoff2015introduction", "the CORA toolbox (toolbox paper)"),
    Citation("althoff2008reachability", "Secs. II-V, Prop. 1 (conservative linearization)"),
    Citation("wetzlinger2021adaptive", "adaptive tuning (CORA algs lin-/poly-adaptive)"),
    Citation("geretti2023archcomp", "Sec. 3.4 (LALO20), Table 4"),
    Citation("althoff2021set", "Def. 3, Sec. 3.1 (zonotopes, order reduction)"),
)
#: CORA options of ddma's default (conservative linearization with fixed settings); the time
#: step defaults to tau / 10 when an algorithm with a fixed step is chosen
DEFAULT_OPTIONS = {"alg": "lin", "tensorOrder": 2, "taylorTerms": 4, "zonotopeOrder": 50}
FIXED_STEP_ALGS = ("lin", "poly")


#: option key (read and removed by the MATLAB bridge) asking for the zonotopes at tau,
#: reduced to this many generators per dimension
SET_ORDER_KEY = "ddma_set_order"


def _json_sets(raw, k):
    """Per row, the list of ``{"c": ..., "G": ...}`` of the bridge's answer (a JSON string
    from the engine, or the decoded list from the file protocol). MATLAB's jsonencode turns
    a one-element array into a scalar and an n x p matrix into a list of rows; both are
    normalised here (G as n rows)."""
    if isinstance(raw, str):
        raw = json.loads(raw) if raw else []
    rows = list(raw) if isinstance(raw, list) else [raw]
    if len(rows) != k:
        raise CORAError(f"CORA returned sets for {len(rows)} of {k} rows")
    out = []
    for row in rows:
        if isinstance(row, dict):
            row = [row]
        zs = []
        for d in row or ():
            c = np.atleast_1d(np.asarray(d["c"], float)).reshape(-1)
            G = np.asarray(d.get("G", []), float)
            n = c.size
            G = np.zeros((n, 0)) if G.size == 0 else G.reshape(n, -1)
            zs.append({"c": c.tolist(), "G": G.tolist()})
        out.append(zs)
    return out


class CORAError(RuntimeError):
    """MATLAB or CORA failed."""


_ENGINE: list = []
_AVAILABLE: list = []


def _engine():
    if _ENGINE:
        return _ENGINE[0]
    try:
        import matlab.engine  # type: ignore[import-not-found]
    except ImportError as err:  # pragma: no cover - depends on the machine
        raise CORAError("the MATLAB Engine for Python is not installed") from err
    eng = matlab.engine.start_matlab()
    cora = os.environ.get("DDMA_CORA")
    if cora:
        eng.addpath(eng.genpath(cora), nargout=0)
    eng.addpath(_matlab_dir(), nargout=0)
    if not eng.exist("nonlinearSys", nargout=1):
        raise CORAError("CORA is not on the MATLAB path (set DDMA_CORA to its folder)")
    _ENGINE.append(eng)
    return eng


def _matlab_command() -> str | None:
    exe = os.environ.get("DDMA_MATLAB", "matlab")
    return shutil.which(exe)


def _matlab_dir() -> str:
    return str(resources.files("ddma.tools.reach") / "matlab")


def _quote(path: str) -> str:
    return "'" + str(path).replace("'", "''") + "'"


def _batch(command: str, timeout: float = 3600) -> subprocess.CompletedProcess:
    exe = _matlab_command()
    if exe is None:
        raise CORAError("no MATLAB command found (set DDMA_MATLAB)")
    cora = os.environ.get("DDMA_CORA")
    pre = f"addpath({_quote(_matlab_dir())}); "
    if cora:
        pre += f"addpath(genpath({_quote(cora)})); "
    args = [exe, command] if os.path.basename(exe).startswith("matlab-batch") else [exe, "-batch"]
    if args[-1] == "-batch":
        args.append(pre + command)
    else:
        args[-1] = pre + command
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout)


def _backend() -> str | None:
    """``"engine"``, ``"batch"`` or None (what :func:`cora_available` found)."""
    if not _AVAILABLE:
        found = None
        try:
            _engine()
            found = "engine"
        except Exception:
            if _matlab_command() is not None:
                try:
                    r = _batch("exit(double(~exist('nonlinearSys', 'class')))", timeout=900)
                    found = "batch" if r.returncode == 0 else None
                except (OSError, subprocess.TimeoutExpired):
                    found = None
        _AVAILABLE.append(found)
    return _AVAILABLE[0]


def cora_available() -> bool:
    """True when MATLAB (Engine for Python, else the ``matlab -batch`` command) runs and
    finds CORA (cached; starting MATLAB takes some seconds)."""
    return _backend() is not None


def _doubles(options) -> dict:
    """Options for the engine with numbers as doubles (the engine would pass Python ints as
    MATLAB int64; the JSON path gives doubles)."""
    out = {}
    for k, v in dict(options).items():
        if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
            v = float(v)
        out[k] = v
    return out


class _EngineSession:
    """Calls ``ddma_cora_box_images`` in the shared MATLAB session."""

    def box_images(self, name, fun, n, m, lo, hi, ulo, uhi, tau, options):
        import matlab  # type: ignore[import-not-found]

        eng = _engine()

        def mat(a):
            return matlab.double(np.asarray(a, float).tolist())

        sets = SET_ORDER_KEY in options
        res = eng.ddma_cora_box_images(
            name, fun, float(n), float(m), mat(lo), mat(hi), mat(ulo), mat(uhi),
            float(tau), _doubles(options), nargout=5 if sets else 4,
        )  # fmt: skip
        ylo, yhi, ok, msg = res[:4]
        out = (
            np.asarray(ylo, float).reshape(-1, n),
            np.asarray(yhi, float).reshape(-1, n),
            np.asarray(ok, bool).reshape(-1),
            str(msg),
        )
        return out + (_json_sets(res[4], len(lo)),) if sets else out

    def version(self) -> str:
        """CORA's version string (``CORAVERSION``), or ``"?"``."""
        try:
            return str(_engine().CORAVERSION(nargout=1))
        except Exception:
            return "?"


class _BatchSession:
    """Runs ``ddma_cora_cli`` with ``matlab -batch`` (one MATLAB start per call)."""

    @staticmethod
    def request(name, fun, n, m, lo, hi, ulo, uhi, tau, options) -> dict:
        """The JSON request ``ddma_cora_cli`` reads (row-major flattened arrays)."""
        return {
            "name": name, "fun": fun, "n": int(n), "m": int(m), "k": len(lo),
            "tau": float(tau),
            "lo": np.asarray(lo, float).ravel().tolist(),
            "hi": np.asarray(hi, float).ravel().tolist(),
            "ulo": np.asarray(ulo, float).ravel().tolist(),
            "uhi": np.asarray(uhi, float).ravel().tolist(),
            "options": dict(options), "cora": os.environ.get("DDMA_CORA", ""),
        }  # fmt: skip

    @staticmethod
    def parse(out: dict, k: int, n: int):
        """``(ylo, yhi, ok, msg)`` from the JSON answer of ``ddma_cora_cli``, plus the sets
        (per row a list of ``{"c", "G"}``) when the answer has them."""
        res = (
            np.asarray(out["lo"], float).reshape(k, n),
            np.asarray(out["hi"], float).reshape(k, n),
            np.asarray(out["ok"], float).reshape(k) > 0.5,
            str(out.get("msg", "")),
        )
        if "sets" in out:
            res = res + (_json_sets(out["sets"], k),)
        return res

    def box_images(self, name, fun, n, m, lo, hi, ulo, uhi, tau, options):
        req = self.request(name, fun, n, m, lo, hi, ulo, uhi, tau, options)
        with tempfile.TemporaryDirectory() as d:
            fin, fout = os.path.join(d, "in.json"), os.path.join(d, "out.json")
            with open(fin, "w") as fh:
                json.dump(req, fh)
            r = _batch(f"ddma_cora_cli({_quote(fin)}, {_quote(fout)})")
            if r.returncode != 0 or not os.path.exists(fout):
                raise CORAError(f"MATLAB failed:\n{(r.stdout + r.stderr)[-3000:]}")
            with open(fout) as fh:
                out = json.load(fh)
        self.cora_version = str(out.get("version", "?"))
        return self.parse(out, len(lo), n)


class CORAOracle(ToolOracle):
    """Successor oracle from CORA's reachability of nonlinear systems.

    - ``field``: a :class:`VectorFieldExpression` of :math:`\\dot x = f(x, u, w)`;
    - ``tau``: the period over which the input is held;
    - ``W``: disturbance box (Box or ``(lo, hi)``; default none); CORA treats it as a
      time-varying uncertain input (Lipschitz-continuous signals with values in ``W``);
    - ``options``: CORA ``options`` struct fields (default :data:`DEFAULT_OPTIONS` with
      ``timeStep = tau / 10``; add ``"R0_type": "polyZonotope"`` for the polynomial
      algorithms);
    - ``batch``: rows per MATLAB call;
    - ``set_order``: generators per dimension of the zonotopes :meth:`set_image` returns
      (CORA's ``reduce(Z, 'girard', set_order)`` of the set at tau);
    - ``session``: an object with ``box_images(...)`` (tests; default the MATLAB engine).
    """

    tool = "CORA"
    sources = SOURCES
    _disturbance_statement = (
        "every disturbance signal with values in W that is Lipschitz continuous in time "
        "(the input class of [althoff2008reachability], Sec. II; constant signals included)"
    )
    _soundness_statement = (
        "conservative linearization encloses every linearization error by a Lagrange "
        "remainder, so the computed set over-approximates the reachable set of the nonlinear "
        "system for Lipschitz-continuous inputs in U [althoff2008reachability, Sec. IV-A and "
        "Prop. 1 in Sec. V; f twice continuously differentiable]; order reduction of a "
        "zonotope is an over-approximating step [althoff2021set, Sec. 3.1, after eq. (14)]; "
        "the interval hull of a set contains it [elementary]"
    )
    _unsourced = (
        "CORA's present implementation of alg 'lin' (fixed time step; ddma relies on the "
        "toolbox paper althoff2015introduction and on CORA's own tests for it)",
    )
    _method_statement = (
        "reach of nonlinearSys (conservative linearization or polynomialization with "
        "Lagrange remainder), interval hull of the time-point set at tau (and that set, "
        "enclosed by a zonotope and order-reduced by CORA, for set_image)"
    )

    def __init__(self, field, tau, W=None, *, options=None, batch=200, session=None, set_order=10):
        super().__init__(field, tau, W)
        self.set_order = int(set_order)
        if self.set_order < 1:
            raise ValueError("set_order must be at least 1")
        self.options = dict(options or DEFAULT_OPTIONS)
        if self.options.get("alg") in FIXED_STEP_ALGS:
            self.options.setdefault("timeStep", self.tau / 10)
        self.batch = int(batch)
        self._session_obj = session
        self._sysname = f"ddma_{field.key}"
        self.name = f"CORA {self.options.get('alg', '?')} (tau = {self.tau:g})"
        self.last_error = ""

    def parameters(self) -> dict:
        """CORA options."""
        return {"options": dict(self.options)}

    def _compute(self, lo, hi, uw_lo, uw_hi):
        s = self._session_obj
        if s is None:
            s = _EngineSession() if _backend() == "engine" else _BatchSession()
        n = lo.shape[1]
        if uw_lo.shape[1] == 0:  # CORA needs at least one input: a dummy u = 0
            uw_lo = uw_hi = np.zeros((lo.shape[0], 1))
        m = uw_lo.shape[1]
        fun = self.field.matlab_handle()
        options = dict(self.options)
        if self._want_sets:
            options[SET_ORDER_KEY] = self.set_order
        outs, sets = [], []
        for a in range(0, len(lo), self.batch):
            b = slice(a, a + self.batch)
            res = s.box_images(
                self._sysname, fun, n, m, lo[b], hi[b], uw_lo[b], uw_hi[b], self.tau,
                options,
            )  # fmt: skip
            ylo, yhi, ok, msg = res[:4]
            if msg:
                self.last_error = msg
            outs.append((ylo, yhi, ok))
            if self._want_sets:
                if len(res) < 5:
                    raise CORAError("the CORA session returned no sets")
                sets.extend(self._zonotopes(res[4], n))
        boxes = (
            np.vstack([o[0] for o in outs]),
            np.vstack([o[1] for o in outs]),
            np.concatenate([o[2] for o in outs]),
        )
        return boxes + (sets,) if self._want_sets else boxes
