"""The ``online_control`` task: a learning controller drives the true system through the
entry's scenario, learning from its own run, and is scored on what an online scheme is for.

Agreed with the maintainer on 2026-12-18 ("for now"; the scores are expected to change in
the comparison phase, so they are an open list: :data:`ONLINE_SCORES`,
:func:`register_online_score`). The scores:

1. safety while learning: steps outside the safe set (``unsafe_steps``; any refutes the run);
2. real time: compute time per step against the sampling period (``time_per_step``,
   ``steps_over_period``);
3. getting better at the task: steps per lap, first against last (``steps_first_lap``,
   ``steps_last_lap``, ``lap_improvement``);
4. learning where it matters: one-step prediction error at the visited states and applied
   inputs, with the model at the end of the run (``prediction_error_visited``).

Not scored, on purpose: the size of the certified safe set (an online scheme gives up
volume for a small update window), and no ranking against offline methods. The scenario
(visit order, laps, start, periodic axes) and the task are ddma's design (new, no source);
the case it was built for is ``makdesi2024online``, Sec. 5.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ..core import is_discrete_time
from ._core import Metric, Task, register_metric, register_task
from ._tasks import time_unit

__all__ = [
    "LearningController",
    "OnlineScenario",
    "OnlineScore",
    "ONLINE_SCORES",
    "online_scenario",
    "ScoreContext",
    "register_online_score",
    "retire_online_score",
    "run_online",
    "score_run",
]


@runtime_checkable
class LearningController(Protocol):
    """Capability of a result of the ``online_control`` task: ``act(x, goal)`` returns the
    input at the state ``x`` (one row) towards the goal set ``goal``, or ``None`` when it
    certifies none; ``learn(x, u, x_next)`` takes the observed transition (``x_next``
    before periodic coordinates are reduced). Optional: ``predict(X, U)`` (rows), the
    one-step prediction of the controller's model, for the prediction error."""

    def act(self, x, goal):
        """Input at x towards goal, or None."""
        ...

    def learn(self, x, u, x_next):
        """Learn from one observed transition."""
        ...


@dataclass(frozen=True)
class OnlineScenario:
    """The closed-loop scenario of an entry: start state, goal sets visited in ``order``
    (names of ``spec.sets``) ``laps`` times, the avoid set (``spec.sets["avoid"]``, may be
    ``None``), and the periodic state axes ``{axis: period}`` (reduced into the state set
    after each step)."""

    start: np.ndarray
    order: tuple[str, ...]
    goals: Mapping[str, Any]
    laps: int
    avoid: Any = None
    periodic: Mapping[int, float] | None = None


def online_scenario(benchmark) -> OnlineScenario:
    """The :class:`OnlineScenario` of an entry, from ``setup["visit_order"]``,
    ``setup["laps"]``, ``setup["start"]``, ``setup["periodic"]`` (by state name) and the
    sets of its specification. Raises ``ValueError`` (the reason) when the entry has none."""
    st, spec = benchmark.setup, benchmark.spec
    for key in ("visit_order", "laps", "start"):
        if key not in st:
            raise ValueError(f"needs a closed-loop scenario (setup[{key!r}])")
    order = tuple(st["visit_order"])
    missing = [n for n in order if n not in spec.sets]
    if missing:
        raise ValueError(f"the goal sets {missing} are not sets of the specification")
    names = list(getattr(benchmark.system, "state_names", ()) or ())
    periodic = {}
    for k, p in (st.get("periodic") or {}).items():
        periodic[names.index(k) if isinstance(k, str) else int(k)] = float(p)
    return OnlineScenario(
        start=np.asarray(st["start"], float),
        order=order,
        goals={n: spec.sets[n] for n in order},
        laps=int(st["laps"]),
        avoid=spec.sets.get("avoid"),
        periodic=periodic or None,
    )


def _reduce(x, X, periodic):
    """Reduce the periodic coordinates of the rows of ``x`` into the box X."""
    if not periodic:
        return x
    x = np.array(x, float, copy=True)
    for j, p in periodic.items():
        x[..., j] = X.lo[j] + np.mod(x[..., j] - X.lo[j], p)
    return x


def run_online(benchmark, controller, scenario: OnlineScenario, rng, laps=None, max_steps=None):
    """Drive the true system with ``controller`` through the scenario.

    At each step: the controller's input towards the current goal (timed), one step of the
    entry's system with a disturbance drawn from its noise with ``rng`` (the same sequence
    for every controller that takes as many steps), the transition given to the controller
    to learn (timed), periodic coordinates reduced. The goal moves to the next set of the
    order when the state lies in the current one. The run ends after ``laps`` laps (default:
    the scenario's), after ``max_steps`` steps, or when the controller gives no input or an
    input outside U (``stopped``). Returns a dict of arrays and counts (``states``,
    ``inputs``, ``unsafe``, ``visits`` (step, goal), ``act_time``, ``learn_time``,
    ``stopped``)."""
    s, X, U = benchmark.system, benchmark.sets["X"], benchmark.sets["U"]
    laps = scenario.laps if laps is None else int(laps)
    n_goals = len(scenario.order)
    max_steps = 1_000 * laps * n_goals if max_steps is None else int(max_steps)
    x = np.asarray(scenario.start, float).copy()
    states, inputs, unsafe, visits = [x.copy()], [], [], []
    act_t, learn_t = [], []
    target, stopped = 0, ""
    # a start inside the first goal is its first visit (step 0)
    if bool(np.asarray(scenario.goals[scenario.order[0]].contains(x[None]))[0]):
        visits.append((0, scenario.order[0]))
        target = 1 % n_goals
    needed = laps * n_goals + 1  # laps full cycles from the first visit of the first goal
    for step in range(1, max_steps + 1):
        if len(visits) >= needed:
            break
        goal = scenario.goals[scenario.order[target]]
        t0 = time.perf_counter()
        u = controller.act(x, goal)
        act_t.append(time.perf_counter() - t0)
        if u is None:
            stopped = f"no certified input at step {step}"
            break
        u = np.asarray(u, float).reshape(-1)
        if not bool(np.all(U.contains(u[None]))):
            stopped = f"input outside U at step {step}"
            break
        w = benchmark.noise.sample(rng, 1)
        x_raw = np.asarray(s.step(x[None], u[None], w), float)[0]
        t0 = time.perf_counter()
        controller.learn(x, u, x_raw)
        learn_t.append(time.perf_counter() - t0)
        x = _reduce(x_raw, X, scenario.periodic)
        bad = not bool(np.all(X.contains(x[None])))
        if scenario.avoid is not None:
            bad |= bool(np.asarray(scenario.avoid.contains(x[None]))[0])
        states.append(x.copy())
        inputs.append(u)
        unsafe.append(bad)
        if bool(np.asarray(goal.contains(x[None]))[0]):
            visits.append((step, scenario.order[target]))
            target = (target + 1) % n_goals
    else:
        if len(visits) < needed:
            stopped = f"step limit {max_steps} reached"
    return {
        "states": np.array(states),
        "inputs": np.array(inputs, float).reshape(len(inputs), s.n_u),
        "unsafe": np.array(unsafe, bool),
        "visits": visits,
        "act_time": np.array(act_t),
        "learn_time": np.array(learn_t),
        "stopped": stopped,
        "n_goals": n_goals,
    }


# ----------------------------------------------------------------------------- scores


@dataclass(frozen=True)
class OnlineScore:
    """One score of the ``online_control`` task: its :class:`Metric` and
    ``compute(run, context) -> value | None`` from the run of :func:`run_online` and a
    :class:`ScoreContext` (``None``: no value for this run)."""

    metric: Metric
    compute: Callable[[dict, Any], Any]


@dataclass(frozen=True)
class ScoreContext:
    """What a score may use besides the run: the entry, the controller after the run, the
    sampling period (s; 1 for an entry without one) and the periodic axes."""

    benchmark: Any
    controller: Any
    period: float
    periodic: Mapping[int, float] | None


#: The scores of the ``online_control`` task, by name (an open list: add, replace or remove
#: scores with :func:`register_online_score` and :func:`retire_online_score`).
ONLINE_SCORES: dict[str, OnlineScore] = {}


def register_online_score(score: OnlineScore, *, replace_existing: bool = False) -> OnlineScore:
    """Add a score to the ``online_control`` task (and its metric to the harness)."""
    name = score.metric.name
    if name in ONLINE_SCORES and not replace_existing:
        raise ValueError(f"online score {name!r} is already registered")
    register_metric(score.metric, replace_existing=True)
    ONLINE_SCORES[name] = score
    return score


def retire_online_score(name: str) -> OnlineScore:
    """Remove a score from the ``online_control`` task (its metric stays registered, so old
    results still read)."""
    return ONLINE_SCORES.pop(name)


def _lap_marks(run):
    """Steps of the visits of the first goal (the first starts lap 1, each next one ends a
    lap): every n-th visit, n the number of goals."""
    n = run["n_goals"]
    return [run["visits"][k][0] for k in range(0, len(run["visits"]), n)]


def _lap_ends(run):
    """Step at which each completed lap ended."""
    return _lap_marks(run)[1:]


def _steps_per_lap(run):
    marks = _lap_marks(run)
    return [b - a for a, b in zip(marks[:-1], marks[1:])]


def _steps_first(run, _):
    laps = _steps_per_lap(run)
    return laps[0] if laps else None


def _steps_last(run, _):
    laps = _steps_per_lap(run)
    return laps[-1] if laps else None


def _improvement(run, _):
    laps = _steps_per_lap(run)
    return laps[0] / laps[-1] if laps else None


def _time_per_step(run, _):
    t = run["act_time"][: len(run["learn_time"])] + run["learn_time"]
    return float(t.mean()) if t.size else None


def _time_max(run, _):
    t = run["act_time"][: len(run["learn_time"])] + run["learn_time"]
    return float(t.max()) if t.size else None


def _over_period(run, ctx):
    t = run["act_time"][: len(run["learn_time"])] + run["learn_time"]
    return float(np.mean(t > ctx.period)) if t.size else None


def _prediction_errors(run, ctx):
    """Per visited step and state coordinate: prediction minus the true successor without
    disturbance (periodic coordinates modulo their period); None without ``predict``."""
    predict = getattr(ctx.controller, "predict", None)
    X, U = run["states"][:-1], run["inputs"]
    if predict is None or len(U) == 0:
        return None
    s = ctx.benchmark.system
    truth = np.asarray(s.step(X, U, np.zeros((len(U), s.n_w))), float)
    err = np.asarray(predict(X, U), float) - truth
    for j, p in (ctx.periodic or {}).items():
        err[:, j] = np.mod(err[:, j] + p / 2, p) - p / 2
    return err


def _scale(ctx):
    """Width of X per coordinate (the period on a periodic axis)."""
    X = ctx.benchmark.sets["X"]
    w = np.asarray(X.hi, float) - np.asarray(X.lo, float)
    for j, p in (ctx.periodic or {}).items():
        w[j] = p
    return w


def _prediction_error(run, ctx):
    """RMS over the visited steps and the state coordinates of the prediction error divided
    by the width of X on that coordinate (dimensionless)."""
    err = _prediction_errors(run, ctx)
    if err is None:
        return None
    rel = err / _scale(ctx)
    ok = np.all(np.isfinite(rel), axis=1)
    return float(np.sqrt(np.mean(rel[ok] ** 2))) if ok.any() else None


def _prediction_error_per_state(run, ctx):
    """RMS prediction error per state coordinate, in the coordinate's units."""
    err = _prediction_errors(run, ctx)
    if err is None:
        return None
    ok = np.all(np.isfinite(err), axis=1)
    return [float(v) for v in np.sqrt(np.mean(err[ok] ** 2, axis=0))] if ok.any() else None


def _prediction_undefined(run, ctx):
    predict = getattr(ctx.controller, "predict", None)
    X, U = run["states"][:-1], run["inputs"]
    if predict is None or len(U) == 0:
        return None
    pred = np.asarray(predict(X, U), float)
    return float(np.mean(~np.all(np.isfinite(pred), axis=1)))


for _s in (
    OnlineScore(
        Metric(
            "unsafe_steps",
            "steps of the closed-loop run that end outside X or in the avoid set (checked at "
            "the sampling instants; 0 for a sound safe learning scheme)",
            "steps",
            "lower",
            family="soundness",
            kind="semantic",
        ),
        lambda run, _: int(run["unsafe"].sum()),
    ),
    OnlineScore(
        Metric(
            "laps_completed",
            "laps of the scenario completed (every goal visited in order) before the run ended",
            "laps",
            "higher",
            family="outcome",
            kind="semantic",
        ),
        lambda run, _: len(_lap_ends(run)),
    ),
    OnlineScore(
        Metric(
            "steps_first_lap",
            "steps the first lap took (shown; the learning shows in steps_last_lap)",
            "steps",
            "lower",
            family="outcome",
            kind="semantic",
            use_in_dominance=False,
        ),
        _steps_first,
    ),
    OnlineScore(
        Metric(
            "steps_last_lap",
            "steps the last completed lap took",
            "steps",
            "lower",
            family="outcome",
            kind="semantic",
        ),
        _steps_last,
    ),
    OnlineScore(
        Metric(
            "lap_improvement",
            "steps of the first lap divided by steps of the last lap (above 1: the task got "
            "faster during the run; shown)",
            "",
            "higher",
            family="outcome",
            kind="semantic",
            use_in_dominance=False,
        ),
        _improvement,
    ),
    OnlineScore(
        Metric(
            "time_per_step",
            "mean wall time per step of the controller (input plus learning), to compare "
            "with the sampling period",
            "s",
            "lower",
            family="cost",
            kind="cost",
            rtol=0.2,
            atol=0.01,
            soft=True,
        ),
        _time_per_step,
    ),
    OnlineScore(
        Metric(
            "time_per_step_max",
            "largest wall time of one step of the controller (input plus learning)",
            "s",
            "lower",
            family="cost",
            kind="cost",
            rtol=0.2,
            atol=0.01,
            soft=True,
            use_in_dominance=False,
        ),
        _time_max,
    ),
    OnlineScore(
        Metric(
            "steps_over_period",
            "fraction of the steps whose compute time (input plus learning) exceeds the "
            "sampling period (0: the scheme keeps up in real time on this machine)",
            "",
            "lower",
            family="cost",
            kind="cost",
            atol=0.01,
            soft=True,
        ),
        _over_period,
    ),
    OnlineScore(
        Metric(
            "prediction_error_visited",
            "RMS one-step prediction error of the controller's model at the visited states "
            "and applied inputs, with the model at the end of the run, against the true "
            "successor without disturbance; each coordinate divided by the width of X on it "
            "(the period on a periodic axis), RMS over steps and coordinates (periodic "
            "coordinates modulo their period; steps where the model predicts nothing are "
            "left out, see prediction_undefined_fraction). In-sample: a learning scheme has "
            "learnt from exactly these transitions",
            "",
            "lower",
            family="tightness",
            kind="semantic",
        ),
        _prediction_error,
    ),
    OnlineScore(
        Metric(
            "prediction_error_visited_per_state",
            "as prediction_error_visited, per state coordinate in its own units, not divided "
            "(list; shown)",
            "state units",
            family="tightness",
            kind="semantic",
        ),
        _prediction_error_per_state,
    ),
    OnlineScore(
        Metric(
            "prediction_undefined_fraction",
            "fraction of the visited steps where the controller's model gives no prediction",
            "",
            "lower",
            family="coverage",
            kind="semantic",
            use_in_dominance=False,
        ),
        _prediction_undefined,
    ),
):
    register_online_score(_s)


def _applies(b):
    if not is_discrete_time(b):
        return (
            "needs a discrete-time system, or a continuous-time one with a sampling period, "
            "which the harness then samples"
        )
    if "U" not in b.sets or "X" not in b.sets:
        return "needs a state set X and an input set U"
    try:
        online_scenario(b)
    except ValueError as exc:
        return str(exc)
    return None


def evaluate_online(benchmark, outcome, ctx) -> dict:
    """Run :func:`run_online` with the outcome's learning controller and compute every
    registered score (:data:`ONLINE_SCORES`). Options: ``budget.options["laps"]`` (default:
    the scenario's) and ``budget.options["max_steps"]``. The disturbances come from the
    harness's stream ``"online-disturbance"`` (same seed for every method). Also reported:
    ``n_steps``, ``steps_per_lap`` (list), and ``stopped`` (why the run ended early, if
    it did)."""
    sc = online_scenario(benchmark)
    opts = ctx.budget.options
    run = run_online(
        benchmark,
        outcome.result,
        sc,
        ctx.rng("online-disturbance"),
        laps=opts.get("laps"),
        max_steps=opts.get("max_steps"),
    )
    return score_run(run, benchmark, outcome.result, sc)


def score_run(run: dict, benchmark, controller, scenario: OnlineScenario) -> dict:
    """The task's metrics of a run of :func:`run_online`: ``n_steps``, ``steps_per_lap``,
    ``stopped`` (if the run ended early) and every registered score
    (:data:`ONLINE_SCORES`) that has a value."""
    sctx = ScoreContext(benchmark, controller, time_unit(benchmark), scenario.periodic)
    out = {"n_steps": len(run["inputs"]), "steps_per_lap": _steps_per_lap(run)}
    if run["stopped"]:
        out["stopped"] = run["stopped"]
    for name, score in ONLINE_SCORES.items():
        v = score.compute(run, sctx)
        if v is not None:
            out[name] = v
    return out


for _m in (
    Metric("n_steps", "steps of the closed-loop run", "steps", family="outcome", kind="semantic"),
    Metric(
        "steps_per_lap",
        "steps each completed lap took (list)",
        "steps",
        family="outcome",
        kind="semantic",
    ),
    Metric(
        "stopped",
        "why the closed-loop run ended before its last lap (text)",
        family="outcome",
        kind="semantic",
    ),
):
    register_metric(_m, replace_existing=True)


def _refuted(m):
    if m.get("unsafe_steps", 0) > 0:
        return f"unsafe_steps = {m['unsafe_steps']}"
    return None


def _vacuous(m):
    if m.get("n_steps", 0) == 0:
        return "the controller gave no input at the start"
    return None


register_task(
    Task(
        "online_control",
        "a learning controller drives the true system through the entry's scenario (goal "
        "sets visited in order, lap after lap, avoiding the avoid set), learning from its "
        "own run; scored on unsafe steps, compute time per step against the sampling "
        "period, steps per lap and prediction error at the visited states",
        evaluate_online,
        # the built-in scores; scores registered later are reported too (the list is
        # only checked at registration)
        ("n_steps", "steps_per_lap", "stopped", *ONLINE_SCORES),
        applies=_applies,
        capabilities=(LearningController,),
        vacuous=_vacuous,
        refuted=_refuted,
    )
)
