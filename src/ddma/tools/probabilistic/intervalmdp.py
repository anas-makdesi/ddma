"""IntervalMDP.jl as an outside solver for interval Markov decision processes.

IntervalMDP.jl ([mathiesen2024intervalmdp]; Julia, MIT licence) computes, by robust value
iteration, the best probability of reaching or avoiding a set of states when the transition
probabilities are known only up to intervals. ddma starts one Julia process
(``julia ddma_intervalmdp.jl``, shipped with ddma), writes each problem as raw arrays into a
temporary directory and reads the answer back. ddma ships none of the tool's code.

What the returned values mean:

- a finite horizon gives the value itself, up to rounding;
- an infinite horizon is cut off when an iteration changes no value by ``eps`` or more. This
  does *not* bound the distance to the true value. The values approach it from below for
  reaching and from above for staying safe [elementary: they are the values of the first k
  steps], so :attr:`IntervalMDPSolution.bound` says ``"lower"`` or ``"upper"``. A
  pessimistic safety value with an infinite horizon is therefore no guarantee.

The strategy is checked where that is possible: the tool computes the value again with the
strategy fixed, and :func:`solve_with_intervalmdp` warns when this does not confirm that the
strategy achieves the computed value (:attr:`IntervalMDPSolution.strategy_holds`). With an
infinite horizon the second computation is cut off in the same way. It can then confirm a
strategy that maximizes reaching or minimizes staying safe, but not one that minimizes
reaching or maximizes staying safe; use a finite horizon for those.

Set up once: install Julia (1.11 or later) and run :func:`setup_intervalmdp`.
``DDMA_INTERVALMDP_PROJECT`` names the Julia environment (default ``DDMA_JULIA_PROJECT``, then
Julia's default environment) and ``DDMA_JULIA`` the Julia executable.
"""

from __future__ import annotations

import dataclasses
import os
import subprocess
import tempfile
import warnings
from pathlib import Path

import numpy as np

from ..reach import juliareach as _jl
from .models import IntervalMDPModel

__all__ = [
    "IntervalMDPError",
    "IntervalMDPSolution",
    "intervalmdp_available",
    "setup_intervalmdp",
    "solve_with_intervalmdp",
]

#: the release ddma was tested with (Julia's General registry)
VERSION = "0.7.0"
REPOSITORY = "https://github.com/Zinoex/IntervalMDP.jl"
#: least relative widening of rows whose bounds sum to 1 within rounding
WIDENING = 1e-12


class IntervalMDPError(RuntimeError):
    """Julia or IntervalMDP.jl is missing, failed, or answered with an error."""


def _project_args() -> list:
    p = os.environ.get("DDMA_INTERVALMDP_PROJECT")
    return [f"--project={p}"] if p else _jl._project_args()


class _Session(_jl._Session):
    """One Julia process running ``ddma_intervalmdp.jl``."""

    error = IntervalMDPError

    def _arguments(self) -> list:
        script = Path(__file__).with_name("julia") / "ddma_intervalmdp.jl"
        return [*_project_args(), str(script)]

    def ask(self, request: dict) -> dict:
        """The tool's answer. When the wait is interrupted, the process is stopped: its late
        answer would otherwise be taken for the answer to the next request."""
        try:
            return super().ask(request)
        except IntervalMDPError:
            raise
        except BaseException:
            self.proc.kill()
            self.proc.wait()
            raise


_SESSION: list = []
_AVAILABLE: dict = {}


def _session() -> _Session:
    """The shared Julia process, started again when it has ended or when the environment
    variables name another executable or environment."""
    key = (_jl._julia(), tuple(_project_args()))
    if not _SESSION or _SESSION[0].proc.poll() is not None or _SESSION[1] != key:
        _close_session()
        _SESSION[:] = [_Session(), key]
    return _SESSION[0]


def _close_session() -> None:
    if _SESSION:
        _SESSION[0].close()
        _SESSION.clear()


def intervalmdp_available() -> bool:
    """True when a Julia executable is found and loads IntervalMDP and JSON (the check runs
    Julia once and is cached; it can take a minute the first time)."""
    exe = _jl._julia()
    if exe is None:
        return False
    key = (exe, tuple(_project_args()))
    if key not in _AVAILABLE:
        try:
            r = subprocess.run(
                [exe, "--startup-file=no", *_project_args(), "-e", "import JSON, IntervalMDP"],
                capture_output=True,
                timeout=1800,
            )
            _AVAILABLE[key] = r.returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            _AVAILABLE[key] = False
    return _AVAILABLE[key]


def setup_intervalmdp(project: str | None = None, revision: str | None = None) -> None:
    """Add IntervalMDP.jl and JSON.jl to the Julia environment ``project``, which is then
    also used by this Python process (default: see the module docstring).

    ``revision``: a commit of the tool's repository to install instead of release 0.7.0, the
    version ddma was tested with."""
    exe = _jl._julia()
    if exe is None:
        raise IntervalMDPError("no Julia executable found (install Julia or set DDMA_JULIA)")
    if project:
        os.environ["DDMA_INTERVALMDP_PROJECT"] = str(project)
    _close_session()  # a running process would keep the version it has loaded
    # the names reach Julia as arguments, not as code
    code = (
        "using Pkg; url, rev, version = ARGS; "
        'tool = isempty(rev) ? PackageSpec(name="IntervalMDP", version=version) : '
        "PackageSpec(url=url, rev=rev); "
        'Pkg.add([PackageSpec(name="JSON"), tool]); Pkg.precompile()'
    )
    args = [exe, "--startup-file=no", *_project_args(), "-e", code]
    done = subprocess.run([*args, REPOSITORY, revision or "", VERSION])
    if done.returncode:
        raise IntervalMDPError("Julia could not install IntervalMDP.jl (see its output above)")
    _AVAILABLE.clear()


@dataclasses.dataclass(frozen=True)
class IntervalMDPSolution:
    """What IntervalMDP.jl returned.

    - ``value``: the probability per state;
    - ``bound``: how ``value`` relates to the value of the problem (with the rows as widened,
      and rounding aside): ``"exact"`` (finite horizon), ``"lower"`` or ``"upper"`` (infinite
      horizon, cut off);
    - ``iterations``, ``residual``: number of iterations and the largest last change;
    - ``strategy``: the pair (row of the model) to use in each state, of shape ``(states,)``
      for an infinite and ``(horizon, states)`` for a finite horizon with the first step
      first; None when not asked for. The entries of states in ``reach`` or ``avoid`` have no
      meaning;
    - ``strategy_value``: what the tool computes with that strategy fixed. With an infinite
      horizon this is cut off too and errs on the same side as ``value``. None without a
      strategy, or when it did not end within ``max_iterations``;
    - ``strategy_holds``: per state, True when ``strategy_value`` confirms that the strategy
      achieves ``value`` up to 1e-9 (finite horizon) or ``max(10 eps, 1e-9)`` (infinite), and
      False when it does not confirm it. None when nothing can be said: without a
      ``strategy_value``, and with an infinite horizon for minimizing a reach or maximizing a
      safety probability;
    - ``widened``: how many rows ddma widened before the tool saw them: all rows with several
      successors whose lower or upper bounds sum to 1 within rounding, because the tool
      refuses a sum on the wrong side of 1. The relative change is about 1e-12, or the amount
      by which the sum misses 1 (at most 1e-9);
    - ``seconds``: the tool's own solving time; ``tool_version``: its version.
    """

    value: np.ndarray
    bound: str
    iterations: int
    residual: float
    strategy: np.ndarray | None
    strategy_value: np.ndarray | None
    strategy_holds: np.ndarray | None
    widened: int
    seconds: float
    tool_version: str


def _states(name, states, n) -> np.ndarray:
    """State numbers from a mask of length ``n`` or a list of numbers."""
    a = np.asarray(states)
    if a.dtype == bool:
        if a.shape != (n,):
            raise ValueError(f"{name} as a mask needs one entry per state")
        return np.flatnonzero(a)
    if a.size == 0:
        return np.zeros(0, np.int64)
    if a.ndim != 1 or not np.issubdtype(a.dtype, np.integer) or a.min() < 0 or a.max() >= n:
        raise ValueError(f"{name} must be a mask or a list of state numbers below {n}")
    return np.unique(a)


def _widen(model: IntervalMDPModel):
    """``(lower, upper, rows)``: bounds the tool accepts. The tool wants sums of at most 1
    (lower) and at least 1 (upper) exactly, which a row of rounded probabilities can miss.
    Such rows get a slightly larger set of distributions, so a pessimistic value can only
    fall and an optimistic one only rise."""
    lo, hi = model.sums()
    counts = np.diff(model.succ_ptr)
    # the tool may add in another order, so rows within rounding of 1 are widened as well,
    # except a single successor, whose sum needs no addition
    # (the rounding error of a sum grows with the number of terms)
    wide = np.maximum(WIDENING, 4 * np.finfo(float).eps * counts)
    margin = np.where(counts == 1, 0.0, wide / 2)
    down, up = lo > 1 - margin, hi < 1 + margin
    f_lo = np.where(down, (1 - wide) / np.maximum(lo, 1), 1.0)
    f_hi = np.where(up, (1 + wide) / np.minimum(hi, 1), 1.0)
    lower = model.lower * np.repeat(f_lo, counts)
    upper = np.minimum(model.upper * np.repeat(f_hi, counts), 1.0)
    return lower, upper, int(np.count_nonzero(down | up))


def _columns(model: IntervalMDPModel) -> np.ndarray:
    """``(states, m)``: the pair behind each action of the tool. The tool gives every state
    the same number m of actions, so a state with fewer repeats its shortest pair, which
    changes neither the maximum nor the minimum over its actions [elementary]."""
    n_actions = np.diff(model.pair_ptr)
    first = model.pair_ptr[:-1]
    size = np.diff(model.succ_ptr)
    order = np.lexsort((size, model.pair_states()))
    shortest = order[first]
    a = np.arange(n_actions.max())
    return np.where(a < n_actions[:, None], first[:, None] + a, shortest[:, None])


def solve_with_intervalmdp(
    model: IntervalMDPModel,
    *,
    reach=None,
    avoid=None,
    horizon: int | None = None,
    satisfaction: str = "pessimistic",
    objective: str = "maximize",
    strategy: bool = False,
    eps: float = 1e-6,
    max_iterations: int = 1_000_000,
    session=None,
) -> IntervalMDPSolution:
    """Solve a reachability, reach-avoid or safety problem with IntervalMDP.jl.

    - ``reach``, ``avoid``: states as a mask or as numbers. ``reach`` alone: reach it;
      both: reach ``reach`` without entering ``avoid`` before; ``avoid`` alone: never enter
      it. The initial state counts (step 0);
    - ``horizon``: number of steps; None for no limit;
    - ``satisfaction``: ``"pessimistic"`` takes the transition probabilities, within their
      bounds, that make the probability smallest, ``"optimistic"`` largest;
    - ``objective``: the actions ``"maximize"`` or ``"minimize"`` the probability;
    - ``strategy``: also return a strategy, and check it (a :class:`RuntimeWarning` when the
      check does not confirm it; see :attr:`IntervalMDPSolution.strategy_holds` for the cases
      that cannot be checked);
    - ``eps``, ``max_iterations``: for an infinite horizon, stop when no value changes by
      ``eps`` or more; an error after ``max_iterations``;
    - ``session``: an object with ``ask(request) -> answer`` and ``version`` (tests; default
      the shared Julia process).
    """
    n = model.n_states
    if reach is None and avoid is None:
        raise ValueError("give reach, avoid or both")
    if satisfaction not in ("pessimistic", "optimistic"):
        raise ValueError("satisfaction must be 'pessimistic' or 'optimistic'")
    if objective not in ("maximize", "minimize"):
        raise ValueError("objective must be 'maximize' or 'minimize'")
    if horizon is not None and (horizon != int(horizon) or horizon < 1):
        raise ValueError("horizon must be a positive integer or None")
    if not 0 < eps < 1:
        raise ValueError("eps must lie between 0 and 1")
    goal = _states("reach", () if reach is None else reach, n)
    bad = _states("avoid", () if avoid is None else avoid, n)
    if np.intersect1d(goal, bad).size:
        raise ValueError("a state is in both reach and avoid")
    kind = "safety" if reach is None else "reachability" if avoid is None else "reach-avoid"

    lower, upper, widened = _widen(model)
    columns = _columns(model)
    pairs = columns.ravel()
    size = np.diff(model.succ_ptr)[pairs]
    colptr = np.concatenate([[0], np.cumsum(size)])
    # transition numbers of the pairs, one after the other
    take = np.arange(colptr[-1]) + np.repeat(model.succ_ptr[pairs] - colptr[:-1], size)
    if max(colptr[-1], pairs.size) >= np.iinfo(np.int32).max:
        raise ValueError("the model is too large for the tool's 32-bit indices")

    tool = _session() if session is None else session
    with tempfile.TemporaryDirectory(prefix="ddma-intervalmdp-") as tmp:
        d = Path(tmp)
        for name, a, kind_ in (
            ("colptr", colptr, "<i8"),
            ("rowval", model.succ[take], "<i8"),
            ("lower", lower[take], "<f8"),
            ("upper", upper[take], "<f8"),
        ):
            a.astype(kind_).tofile(d / f"{name}.bin")
        answer = tool.ask(
            {
                "cmd": "solve",
                "dir": str(d),
                "states": n,
                "actions": int(columns.shape[1]),
                "transitions": int(colptr[-1]),
                "property": kind,
                "reach": goal.tolist(),
                "avoid": bad.tolist(),
                "horizon": None if horizon is None else int(horizon),
                "eps": float(eps),
                "max_iterations": int(max_iterations if horizon is None else horizon),
                "satisfaction": satisfaction,
                "objective": objective,
                "strategy": bool(strategy),
            }
        )

        def result(name, dtype, shape):
            a = np.fromfile(d / f"{name}.bin", dtype)
            if a.size != np.prod(shape):
                raise IntervalMDPError(f"the tool returned {a.size} numbers for {name}")
            return a.reshape(shape)

        value = result("value", "<f8", (n,))
        chosen = fixed = holds = None
        if strategy:
            shape = (n,) if horizon is None else (int(horizon), n)
            action = result("strategy", "<i8", shape)
            if action.min() < 0 or action.max() >= columns.shape[1]:
                raise IntervalMDPError("the tool returned a strategy with an unknown action")
            chosen = columns[np.arange(n), action]
            if (d / "strategy_value.bin").exists():
                fixed = result("strategy_value", "<f8", (n,))
    if not np.all(np.isfinite(value)):
        raise IntervalMDPError("the tool returned a value that is not a number")
    # With an infinite horizon, strategy_value errs downwards for reaching and upwards for
    # staying safe: only then on the cautious side when reaching is maximized or safety is
    # minimized.
    checkable = horizon is not None or (kind == "safety") == (objective == "minimize")
    problem = None
    if strategy and fixed is None:
        problem = f"no convergence within {max_iterations} iterations with the strategy fixed"
    elif strategy and checkable:
        short = value - fixed if objective == "maximize" else fixed - value
        holds = short <= (1e-9 if horizon is not None else max(10 * eps, 1e-9))
        if not holds.all():
            problem = f"{np.count_nonzero(~holds)} of {n} states, largest gap {short.max():.3g}"
    if problem:
        warnings.warn(
            f"IntervalMDP.jl {tool.version}: could not confirm that the returned strategy "
            f"achieves the computed value ({problem}); see strategy_holds and strategy_value",
            RuntimeWarning,
            stacklevel=2,
        )
    bound = "exact" if horizon is not None else "upper" if kind == "safety" else "lower"
    return IntervalMDPSolution(
        value=value,
        bound=bound,
        iterations=int(answer["iterations"]),
        residual=float(answer["residual"]),
        strategy=chosen,
        strategy_value=fixed,
        strategy_holds=holds,
        widened=widened,
        seconds=float(answer["seconds"]),
        tool_version=str(tool.version),
    )
