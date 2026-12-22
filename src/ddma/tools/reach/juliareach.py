"""JuliaReach (ReachabilityAnalysis.jl, Taylor-model method TMJets) as a successor oracle.

[bogomolov2019juliareach] describe the JuliaReach toolbox; its method for nonlinear vector
fields is TMJets, validated integration with Taylor models ([benet2019taylormodels]; the
method JuliaReach runs in the ARCH-COMP nonlinear category, [geretti2023archcomp]). ddma
starts one Julia process per oracle (``julia ddma_server.jl``, shipped with ddma) and sends
it the cells in batches, so Julia compiles the vector field once.

Inputs and disturbances enter as extra states with derivative zero (constant parameters as
states [elementary]), so the disturbance is CONSTANT over each period: the boxes cover every
constant :math:`w \\in W` on ``[0, tau]``, not every time-varying signal. The assumption
says so; ``constant_disturbance=True`` records that the caller's model holds the
disturbance constant per period (as ddma's sampled systems do). A row whose integration
logs any warning (a Taylor-model step that could not be validated is only a warning in
TaylorModels.jl, which uses the validation of [bunger2020taylor]) is rejected.

Set up once: install Julia (1.10 or later) and run :func:`setup_juliareach` (adds
ReachabilityAnalysis.jl and JSON.jl to a Julia environment; ``DDMA_JULIA_PROJECT`` names it,
default the Julia default environment). ``DDMA_JULIA`` names the Julia executable (default
``julia`` on the path).
"""

from __future__ import annotations

import atexit
import json
import os
import shutil
import subprocess
import tempfile
from importlib import resources

import numpy as np

from ...core import Citation
from ._base import ToolOracle

__all__ = ["JuliaReachOracle", "juliareach_available", "setup_juliareach", "JuliaReachError"]

SOURCES = (
    Citation("bogomolov2019juliareach", "the JuliaReach toolbox (toolbox paper)"),
    Citation("benet2019taylormodels", "validated solutions of ODEs with Taylor models"),
    Citation("bunger2020taylor", "validation of a Taylor-model step (epsilon inflation)"),
    Citation("geretti2023archcomp", "Sec. 3.4 (LALO20), Table 4"),
    Citation("althoff2021set", "Sec. 3.1 (order reduction)"),
)
#: TMJets defaults of ReachabilityAnalysis.jl 0.33 (src/Algorithms/TMJets/common.jl)
DEFAULT_OPTIONS = {"orderT": 8, "orderQ": 2, "abstol": 1e-10, "maxsteps": 2000, "adaptive": True}


class JuliaReachError(RuntimeError):
    """The Julia process failed or answered with an error."""


def _julia() -> str | None:
    exe = os.environ.get("DDMA_JULIA", "julia")
    return shutil.which(exe) or (exe if os.path.isfile(exe) else None)


def _project_args() -> list:
    p = os.environ.get("DDMA_JULIA_PROJECT")
    return [f"--project={p}"] if p else []


def _server_path() -> str:
    return str(resources.files("ddma.tools.reach") / "julia" / "ddma_server.jl")


_AVAILABLE: dict = {}
_IMPORT = "import JSON, ReachabilityAnalysis"


def juliareach_available() -> bool:
    """True when a Julia executable is found and loads ReachabilityAnalysis and JSON (the
    check runs Julia once and is cached; it can take a minute the first time)."""
    exe = _julia()
    if exe is None:
        return False
    key = (exe, tuple(_project_args()))
    if key not in _AVAILABLE:
        try:
            r = subprocess.run(
                [
                    exe,
                    "--startup-file=no",
                    *_project_args(),
                    "-e",
                    "import JSON, ReachabilityAnalysis",
                ],
                capture_output=True,
                timeout=1800,
            )
            _AVAILABLE[key] = r.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            _AVAILABLE[key] = False
    return _AVAILABLE[key]


def setup_juliareach(project: str | None = None) -> None:
    """Add ReachabilityAnalysis.jl and JSON.jl to the Julia environment ``project`` (default
    ``DDMA_JULIA_PROJECT`` or Julia's default environment), with the versions ddma was
    tested with (ReachabilityAnalysis 0.33, as in ddma's ``julia/Project.toml``). A given
    ``project`` is also set as ``DDMA_JULIA_PROJECT`` for this Python process, so the
    oracles use it."""
    exe = _julia()
    if exe is None:
        raise JuliaReachError("no Julia executable found (install Julia or set DDMA_JULIA)")
    if project:
        os.environ["DDMA_JULIA_PROJECT"] = str(project)
    args = _project_args()
    code = (
        'using Pkg; Pkg.add([PackageSpec(name="JSON"), '
        'PackageSpec(name="ReachabilityAnalysis", version="0.33")]); Pkg.precompile()'
    )
    subprocess.run([exe, "--startup-file=no", *args, "-e", code], check=True)
    _AVAILABLE.clear()


class _Session:
    """One Julia process that answers JSON lines, here running ``ddma_server.jl``.
    Subclasses for other Julia tools set ``error`` and ``_arguments``."""

    error = JuliaReachError

    def _arguments(self) -> list:
        """Julia's arguments: the environment and the script."""
        return [*_project_args(), _server_path()]

    def __init__(self):
        exe = _julia()
        if exe is None:
            raise self.error("no Julia executable found (install Julia or set DDMA_JULIA)")
        self._log = tempfile.TemporaryFile(mode="w+")
        self.proc = subprocess.Popen(
            [exe, "--startup-file=no", *self._arguments()],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._log,
            text=True,
            bufsize=1,
        )
        hello = self._read()
        self.version = hello.get("version", "?")
        self.julia_version = hello.get("julia", "?")
        atexit.register(self.close)

    def _read(self) -> dict:
        while True:
            line = self.proc.stdout.readline()
            if not line:
                self._log.seek(0)
                tail = self._log.read()[-3000:]
                raise self.error(f"the Julia process stopped; its log ends with:\n{tail}")
            line = line.strip()
            if line.startswith("{"):
                answer = json.loads(line)
                if "error" in answer:
                    raise self.error(answer["error"])
                return answer

    def ask(self, request: dict) -> dict:
        self.proc.stdin.write(json.dumps(request) + "\n")
        self.proc.stdin.flush()
        return self._read()

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write('{"cmd": "quit"}\n')
                self.proc.stdin.flush()
                self.proc.wait(timeout=10)
            except Exception:
                self.proc.kill()


_SESSION: list = []


def _session() -> _Session:
    if not _SESSION or _SESSION[0].proc.poll() is not None:
        _SESSION[:] = [_Session()]
    return _SESSION[0]


class JuliaReachOracle(ToolOracle):
    """Successor oracle from JuliaReach's Taylor-model method (TMJets).

    - ``field``: a :class:`VectorFieldExpression` of :math:`\\dot x = f(x, u, w)`;
    - ``tau``: the period over which the input is held;
    - ``W``: disturbance box (Box or ``(lo, hi)``; default none);
    - ``options``: TMJets settings (``orderT``, ``orderQ``, ``abstol``, ``maxsteps``,
      ``adaptive``; defaults :data:`DEFAULT_OPTIONS`);
    - ``constant_disturbance``: the caller states that the disturbance is constant over
      each period, which is what the boxes cover (see the module docstring);
    - ``batch``: rows per request to Julia;
    - ``set_order``: order of the zonotopes :meth:`set_image` returns (the zonotope
      enclosure of the Taylor model at tau, projected on the states, reduced with
      LazySets' ``reduce_order``);
    - ``session``: an object with ``ask(request) -> answer`` (tests; default the shared
      Julia process).
    """

    tool = "JuliaReach"
    sources = SOURCES
    _method_statement = (
        "TMJets (validated Taylor-model integration, ReachabilityAnalysis.jl), box of the "
        "Taylor model at the time point tau (and its zonotope enclosure, order-reduced by "
        "LazySets, for set_image)"
    )

    def __init__(
        self,
        field,
        tau,
        W=None,
        *,
        options=None,
        constant_disturbance=False,
        batch=500,
        session=None,
        taylorize=True,
        set_order=10,
    ):
        super().__init__(field, tau, W)
        self.set_order = int(set_order)
        if self.set_order < 1:
            raise ValueError("set_order must be at least 1")
        self.options = {**DEFAULT_OPTIONS, **(options or {})}
        self.batch = int(batch)
        self.taylorize = bool(taylorize)
        self._session_obj = session
        self._fname = f"ddma_f_{field.key}" + ("" if self.taylorize else "_plain")
        self._defined_in = None  # the session the field was defined in
        self.last_errors: list = []
        self.name = f"JuliaReach TMJets (tau = {self.tau:g})"
        self.constant_disturbance = bool(constant_disturbance)
        if not self.constant_disturbance:
            self._disturbance_statement = (
                "every disturbance w in W held CONSTANT over [0, tau] (TMJets has no "
                "time-varying disturbances; a time-varying disturbance is not covered)"
            )
        else:
            self._disturbance_statement = (
                "every disturbance w in W held constant over [0, tau] (stated by the caller "
                "to be the disturbance model)"
            )

    _soundness_statement = (
        "TMJets integrates with Taylor models, which rigorously bound the solution "
        "[benet2019taylormodels]; each step's remainder is validated by epsilon inflation "
        "[bunger2020taylor], and ddma rejects any row in which the tool logged a warning "
        "(a step it could not validate); the Taylor model evaluated at the time point tau "
        "and its zonotope enclosure contain its range [elementary]; order reduction is an "
        "over-approximating step [althoff2021set, Sec. 3.1, after eq. (14)]"
    )
    _unsourced = (
        "a theorem that TMJets' flowpipe encloses the solution (benet2019taylormodels is an "
        "extended abstract stating rigour without a theorem; the validation theorem of "
        "bunger2020taylor was not read by ddma)",
    )

    def _covers_model(self) -> bool:
        """Constant disturbances only: covered when the caller says the model's disturbance
        is constant over each period, or when W is a single point."""
        return self.constant_disturbance or bool(np.all(self.w_hi == self.w_lo))

    def _current(self):
        return self._session_obj if self._session_obj is not None else _session()

    def parameters(self) -> dict:
        """TMJets settings."""
        return {"method": "TMJets", **self.options}

    def _compute(self, lo, hi, uw_lo, uw_hi):
        N = lo.shape[1] + uw_lo.shape[1]
        sess = self._current()
        if self._defined_in is not sess:  # first call, or a new Julia process after a restart
            sess.ask(
                {
                    "cmd": "define",
                    "name": self._fname,
                    "code": self.field.julia_function(self._fname),
                    "dim": N,
                    "taylorize": self.taylorize,
                }
            )
            self._defined_in = sess
        zlo, zhi = np.hstack([lo, uw_lo]), np.hstack([hi, uw_hi])
        n = lo.shape[1]
        outs_lo, outs_hi, outs_ok, sets = [], [], [], []
        for s in range(0, len(zlo), self.batch):
            req = {
                "cmd": "boxes",
                "name": self._fname,
                "n": n,
                "tau": self.tau,
                "lo": zlo[s : s + self.batch].tolist(),
                "hi": zhi[s : s + self.batch].tolist(),
                "options": self.options,
            }
            if self._want_sets:
                req["set_order"] = self.set_order
            a = sess.ask(req)
            if self._want_sets:
                if "sets" not in a:
                    raise JuliaReachError("the Julia process returned no sets")
                sets.extend(self._zonotopes(a["sets"], n))
            outs_lo.append(np.asarray(a["lo"], float).reshape(-1, n))
            outs_hi.append(np.asarray(a["hi"], float).reshape(-1, n))
            outs_ok.append(np.asarray(a["ok"], bool))
            if a.get("errors"):
                self.last_errors = list(a["errors"])
        boxes = np.vstack(outs_lo), np.vstack(outs_hi), np.concatenate(outs_ok)
        return boxes + (sets,) if self._want_sets else boxes
