"""The probabilistic model checker PRISM as an outside tool: model files in, values out.

PRISM (`kwiatkowska2011prism`) checks temporal-logic and reward properties of Markov chains
and Markov decision processes, also when the transition probabilities are only known up to
intervals. ddma talks to it through PRISM's plain text model files (manual of PRISM 4.12,
"Explicit model files") and its command line, never by linking it: PRISM is under the GPL,
version 2, and ddma ships none of its code.

- :func:`write_model` / :func:`read_model` write and read the files of an
  :class:`~ddma.tools.probabilistic.models.IntervalMDPModel` (``.tra`` transitions, ``.lab``
  labels and initial states, ``.srew`` / ``.trew`` rewards). A model with
  ``lower == upper`` everywhere is written as an ordinary MDP, any other as an interval MDP;
  with ``chain=True`` (one pair per state) as a Markov chain or interval Markov chain.
- :func:`check` runs PRISM on a model and one property and returns the value at *every*
  state (:class:`PrismResult`), on request with an optimal strategy
  (:class:`PrismStrategy`).

**Properties** are PRISM's own strings, with labels in double quotes, for example
``'Pmaxmin=? [ !"unsafe" U "goal" ]'`` or ``'Pmaxmin=? [ G F "goal" ]'``. On an interval model
the first of the two words is for the strategy and the second for the probabilities inside the
intervals: ``Pmaxmin`` is the robust value (the strategy maximises, the probabilities are the
worst case, chosen anew at each step). PRISM reads a single ``Pmax`` as ``Pmaxmax``, the
*best* case, so :func:`check` refuses single-word queries on interval models.

**What PRISM does not do, and what this module does about it** (source of PRISM 4.12,
``explicit/UMDPModelChecker.java`` and ``explicit/IMDPSimple.java``):

- Interval models whose lower bound is 0 on a transition with a positive upper bound are
  refused by PRISM for every query. :func:`check` says so before starting PRISM. Raising the
  bound to a small positive number is *not* a safe repair: with a self-loop that may have
  probability 1, any positive bound on leaving changes the worst-case reachability
  probability from 0 to 1.
- Interval models are solved by value iteration, which stops when two iterates are close;
  this gives no bound on the error (`baier2017ensuring`, Sec. 1, for ordinary MDPs). The same
  holds for the default method on ordinary MDPs. Only ``method="interval"`` (interval
  iteration, ordinary models only) brackets the value. Step-bounded queries are exact up to
  rounding.

Pairs keep their order: the k-th pair of a state is PRISM's choice k, whatever its action
label.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .models import IntervalMDPModel

__all__ = [
    "PrismError",
    "PrismResult",
    "PrismStrategy",
    "check",
    "prism_binary",
    "prism_version",
    "read_model",
    "read_strategy",
    "write_model",
]

METHODS = {"value": "-valiter", "gauss-seidel": "-gs", "interval": "-ii"}
_BUILTIN = ("init", "deadlock")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_ONE_WORD = re.compile(r"\b[PR]\s*(?:\{[^}]*\}\s*)?(?:min|max)\s*=\s*\?")
_TYPES = {"DTMC", "IDTMC", "MDP", "IMDP"}


class PrismError(RuntimeError):
    """PRISM stopped with an error; the message holds PRISM's own error lines."""


# ---------------------------------------------------------------------------- model files
def _is_interval(model) -> bool:
    return not np.array_equal(model.lower, model.upper)


def _check_chain(model, chain: bool) -> None:
    if chain and (np.diff(model.pair_ptr) != 1).any():
        raise ValueError("chain=True needs exactly one pair per state")


def _zero_lower(model) -> np.ndarray:
    """Transitions with lower bound 0 and a positive upper bound."""
    return np.flatnonzero((model.lower == 0) & (model.upper > 0))


def _rows(model):
    """``(state, choice, pair)`` of every transition, and the mask of those with a positive
    upper bound (the others cannot happen and are not written)."""
    state_of_pair = model.pair_states()
    choice_of_pair = np.arange(model.n_pairs) - model.pair_ptr[state_of_pair]
    pair = np.repeat(np.arange(model.n_pairs), np.diff(model.succ_ptr))
    return state_of_pair[pair], choice_of_pair[pair], pair, model.upper > 0


def _state_sets(labels, n: int) -> dict:
    out = {}
    for name, states in (labels or {}).items():
        if not _IDENT.match(name) or name in _BUILTIN:
            raise ValueError(f"{name!r} is not a label name PRISM accepts")
        a = np.asarray(states)
        if a.dtype == bool:
            if a.shape != (n,):
                raise ValueError(f"label {name!r}: a mask needs one entry per state")
            a = np.flatnonzero(a)
        a = np.unique(a.astype(np.int64).ravel())
        if a.size and (a[0] < 0 or a[-1] >= n):
            raise ValueError(f"label {name!r}: state index out of range")
        out[name] = a
    return out


def write_model(
    model: IntervalMDPModel,
    path,
    labels=None,
    *,
    initial: int = 0,
    chain: bool = False,
    state_rewards=None,
    pair_rewards=None,
) -> list[Path]:
    """Write ``model`` as PRISM explicit files next to ``path`` (without extension) and
    return the files written.

    ``labels``: ``{name: states}`` with a Boolean mask or state indices; ``initial``: the
    initial state (PRISM's label ``init``); ``chain=True`` writes a Markov chain;
    ``state_rewards`` (one per state) and ``pair_rewards`` (one per pair, collected when the
    pair is used) form the reward structure ``r``. Numbers are written so that they read back
    to the same double."""
    _check_chain(model, chain)
    base = Path(path)
    n = model.n_states
    if not 0 <= int(initial) < n:
        raise ValueError("initial state out of range")
    sets = _state_sets(labels, n)
    state, choice, pair, keep = _rows(model)
    succ = model.succ[keep].tolist()
    lo = model.lower[keep].tolist()
    up = model.upper[keep].tolist()
    s_, k_ = state[keep].tolist(), choice[keep].tolist()
    interval = _is_interval(model)
    val = [f"[{a!r},{b!r}]" for a, b in zip(lo, up)] if interval else [repr(a) for a in lo]
    kind = ("I" if interval else "") + ("DTMC" if chain else "MDP")
    n_pairs = model.n_pairs
    size = f"{n} {len(succ)}" if chain else f"{n} {n_pairs} {len(succ)}"
    files = [base.with_name(base.name + ".tra"), base.with_name(base.name + ".lab")]
    with open(files[0], "w") as f:
        f.write(f"# Transitions ({kind})\n{size}\n")
        if chain:
            f.writelines(f"{s} {t} {v}\n" for s, t, v in zip(s_, succ, val))
        else:
            f.writelines(f"{s} {k} {t} {v}\n" for s, k, t, v in zip(s_, k_, succ, val))
    names = ["init", "deadlock", *sets]
    of_state: dict[int, list[int]] = {int(initial): [0]}
    for i, name in enumerate(sets, start=2):
        for s in sets[name].tolist():
            of_state.setdefault(s, []).append(i)
    with open(files[1], "w") as f:
        f.write("# Labels\n" + " ".join(f'{i}="{x}"' for i, x in enumerate(names)) + "\n")
        f.writelines(f"{s}: {' '.join(map(str, of_state[s]))}\n" for s in sorted(of_state))
    if state_rewards is not None:
        r = np.asarray(state_rewards, float)
        if r.shape != (n,) or not np.isfinite(r).all():
            raise ValueError("state_rewards needs one finite number per state")
        nz = np.flatnonzero(r)
        files.append(base.with_name(base.name + ".srew"))
        with open(files[-1], "w") as f:
            f.write(f'# Reward structure "r"\n# State rewards\n{n} {nz.size}\n')
            f.writelines(f"{s} {float(r[s])!r}\n" for s in nz.tolist())
    if pair_rewards is not None:
        if chain:
            raise ValueError("a chain has one pair per state: use state_rewards")
        r = np.asarray(pair_rewards, float)
        if r.shape != (n_pairs,) or not np.isfinite(r).all():
            raise ValueError("pair_rewards needs one finite number per pair")
        rt = r[pair[keep]]
        nz = np.flatnonzero(rt)
        files.append(base.with_name(base.name + ".trew"))
        with open(files[-1], "w") as f:
            f.write('# Reward structure "r"\n# Transition rewards\n')
            f.write(f"{n} {n_pairs} {nz.size}\n")
            f.writelines(f"{s_[i]} {k_[i]} {succ[i]} {float(rt[i])!r}\n" for i in nz.tolist())
    return files


def _data_lines(path):
    """The first line of a PRISM file and its lines without comments and blanks."""
    lines = Path(path).read_text().splitlines()
    head = lines[0].strip() if lines else ""
    return head, [x.strip() for x in lines if x.strip() and not x.lstrip().startswith("#")]


def read_model(path):
    """Read the PRISM files ``path.tra`` and, when it exists, ``path.lab``.

    Returns ``(model, labels, initial)``: ``labels`` maps names to Boolean masks, ``initial``
    is the array of initial states (state 0 without a ``.lab`` file, as in PRISM). Markov
    chains get one pair per state. ``pair_action`` is PRISM's choice number; action names in
    the file are dropped. Fractions, the row form, CTMCs and POMDPs, which PRISM can also
    store, are refused."""
    base = Path(path)
    head, lines = _data_lines(base.with_name(base.name + ".tra"))
    if not lines:
        raise ValueError(f"{base}.tra holds no model")
    size = [int(x) for x in lines[0].split()]
    if len(size) not in (2, 3):
        raise ValueError("only Markov chains and MDPs (with or without intervals) are read")
    m = re.match(r"# Transitions \((\w+)\)", head)
    if m and m.group(1) not in _TYPES:
        raise ValueError(f"model type {m.group(1)} is not read")
    chain, n = len(size) == 2, size[0]
    first = 2 if chain else 3
    rows: dict[tuple[int, int], list] = {}
    for line in lines[1:]:
        p = line.split()
        if len(p) not in (first + 1, first + 2) or "/" in p[first]:
            raise ValueError(f"unexpected transition line {line!r}")
        s, k = int(p[0]), 0 if chain else int(p[1])
        v = p[first]
        a, b = v[1:-1].split(",") if v.startswith("[") else (v, v)
        rows.setdefault((s, k), []).append((int(p[first - 1]), float(a), float(b)))
    if sum(map(len, rows.values())) != size[-1]:
        raise ValueError("the file does not hold the number of transitions it announces")
    keys = sorted(rows)
    n_pairs = np.zeros(n, np.int64)
    for s, k in keys:
        if not 0 <= s < n:
            raise ValueError(f"state {s} is out of range")
        if k != n_pairs[s]:
            raise ValueError(f"the choices of state {s} are not numbered 0, 1, ...")
        n_pairs[s] += 1
    flat = [e for key in keys for e in sorted(rows[key])]
    model = IntervalMDPModel(
        pair_ptr=np.concatenate([[0], np.cumsum(n_pairs)]),
        pair_action=np.array([k for _, k in keys]),
        succ_ptr=np.concatenate([[0], np.cumsum([len(rows[key]) for key in keys])]).astype(
            np.int64
        ),
        succ=np.array([e[0] for e in flat], np.int64),
        lower=np.array([e[1] for e in flat], float),
        upper=np.array([e[2] for e in flat], float),
    )
    lab = base.with_name(base.name + ".lab")
    if not lab.exists():
        return model, {}, np.array([0])
    _, lines = _data_lines(lab)
    names = {int(i): x for i, x in re.findall(r'(\d+)="([^"]+)"', lines[0])}
    masks = {x: np.zeros(n, bool) for x in names.values()}
    for line in lines[1:]:
        s, idx = line.split(":")
        for i in idx.split():
            masks[names[int(i)]][int(s)] = True
    initial = np.flatnonzero(masks.pop("init", np.arange(n) == 0))
    masks.pop("deadlock", None)
    return model, masks, initial


# ---------------------------------------------------------------------------- running PRISM
def prism_binary() -> str | None:
    """Path of PRISM's command-line program (``DDMA_PRISM_BIN``: the program or the folder
    that holds it; else ``PATH``), or None."""
    b = os.environ.get("DDMA_PRISM_BIN")
    if b:
        p = Path(b)
        p = p / "prism" if p.is_dir() else p
        return str(p) if p.is_file() else None
    return shutil.which("prism")


def _require_binary() -> str:
    exe = prism_binary()
    if exe is None:
        raise RuntimeError("PRISM not found: set DDMA_PRISM_BIN or put prism on PATH")
    return exe


def prism_version() -> str:
    """Version of the PRISM found, for example ``"4.12"``."""
    res = subprocess.run([_require_binary(), "-version"], capture_output=True, text=True)
    m = re.search(r"PRISM version (\S+)", res.stdout)
    if not m:
        raise PrismError(f"no PRISM version in: {(res.stdout + res.stderr).strip()!r}")
    return m.group(1)


@dataclass
class PrismStrategy:
    """An optimal strategy found by PRISM: with memory value ``memory[i]`` in state
    ``state[i]``, use the ``choice[i]``-th pair of that state, which is pair ``pair[i]`` of the
    model. States (with memory values) for which PRISM fixed nothing, for example target
    states, are left out.

    ``memory`` is ``None`` for strategies that need none (unbounded reachability). For
    step-bounded properties it counts the steps taken so far. For other temporal-logic
    formulas it is the state of PRISM's automaton of the formula (of its negation for minimum
    probabilities), kept in ``automaton`` as HOA text for :func:`ddma.core.read_hoa`."""

    state: np.ndarray
    memory: np.ndarray | None
    choice: np.ndarray
    pair: np.ndarray
    automaton: str | None = None

    def pair_of_state(self, n_states: int) -> np.ndarray:
        """Pair per state (``-1`` where nothing is fixed) of a strategy without memory."""
        if self.memory is not None:
            raise ValueError("the strategy has memory: use state, memory and pair")
        out = np.full(n_states, -1, np.int64)
        out[self.state] = self.pair
        return out


@dataclass
class PrismResult:
    """Result of :func:`check`. ``values``: one entry per state (float; bool for a property
    with a bound such as ``P>=0.9 [...]``); ``value``: the entry of the initial state;
    ``bracketed``: whether the method bounds the error of its numbers (interval iteration);
    ``seconds``: time of the whole run (start of Java and reading included); ``warnings``:
    PRISM's warnings; ``log``: its output; ``command``: the options used."""

    values: np.ndarray
    value: float | bool
    strategy: PrismStrategy | None
    bracketed: bool
    seconds: float
    warnings: list[str] = field(default_factory=list)
    log: str = ""
    command: list[str] = field(default_factory=list)


def read_strategy(path, model: IntervalMDPModel, automaton: str | None = None) -> PrismStrategy:
    """Read a strategy file written by PRISM with ``-exportstrat
    <file>:type=indices,states=false`` (lines ``state=choice`` or ``state,memory=choice``)."""
    state, memory, choice = [], [], []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        m = re.fullmatch(r"(\d+)(?:,(\d+))?=(\d+)", line.strip())
        if not m:
            raise PrismError(f"unexpected strategy line {line!r}")
        state.append(int(m.group(1)))
        memory.append(-1 if m.group(2) is None else int(m.group(2)))
        choice.append(int(m.group(3)))
    s, k = np.array(state, np.int64), np.array(choice, np.int64)
    mem = np.array(memory, np.int64)
    ptr = model.pair_ptr
    if (k >= ptr[s + 1] - ptr[s]).any():
        raise PrismError("the strategy names a choice the model does not have")
    has_memory = bool(mem.size and mem[0] >= 0)
    return PrismStrategy(
        s, mem if has_memory else None, k, ptr[s] + k, automaton if has_memory else None
    )


def _read_vector(path, n: int) -> np.ndarray:
    words = Path(path).read_text().split()
    if len(words) != n:
        raise PrismError(f"PRISM returned {len(words)} values for {n} states")
    if set(words) <= {"true", "false"}:
        return np.array([w == "true" for w in words])
    return np.array([float(w) for w in words])


def check(
    model: IntervalMDPModel,
    prop: str,
    labels=None,
    *,
    initial: int = 0,
    chain: bool = False,
    state_rewards=None,
    pair_rewards=None,
    strategy: bool = False,
    method: str | None = None,
    epsilon: float | None = None,
    max_iterations: int | None = None,
    java_memory: str | None = None,
    timeout: float | None = None,
    extra: tuple[str, ...] = (),
    workdir=None,
) -> PrismResult:
    """Check one PRISM property on ``model`` and return its value at every state.

    ``labels``, ``initial``, ``chain`` and the rewards are those of :func:`write_model`.
    ``strategy=True`` also returns an optimal strategy. ``method``: ``"value"``,
    ``"gauss-seidel"`` or ``"interval"`` (interval iteration, ordinary models only; the only
    one that brackets the value), default PRISM's choice; ``epsilon``: threshold of the
    stopping test (PRISM's default 1e-6, relative); ``java_memory``: Java heap, such as
    ``"4g"``; ``extra``: further PRISM options. Runs PRISM's explicit engine in its own
    process; raises :class:`PrismError` when PRISM reports an error and ``ValueError`` for
    the inputs named in the module text."""
    _check_chain(model, chain)
    interval = _is_interval(model)
    if interval:
        if _ONE_WORD.search(prop):
            raise ValueError(
                "an interval model needs two words, strategy then probabilities, such as "
                "Pmaxmin=? (robust) or Pmaxmax=? (best case); PRISM reads Pmax=? as Pmaxmax=?"
                if not chain
                else "write Pminmin=? or Pmaxmax=? for the lowest or highest value of an "
                "interval chain"
            )
        zero = _zero_lower(model)
        if zero.size:
            raise ValueError(
                f"{zero.size} transitions have lower bound 0 and a positive upper bound (the "
                f"first is number {int(zero[0])}); PRISM does not check such interval models"
            )
        if method == "interval":
            raise ValueError("PRISM has no interval iteration for interval models")
    if method is not None and method not in METHODS:
        raise ValueError(f"method must be one of {sorted(METHODS)}")
    if strategy and chain:
        raise ValueError("a chain has no strategy")
    exe = _require_binary()
    with tempfile.TemporaryDirectory(dir=workdir) as d:
        base = Path(d) / "model"
        files = write_model(
            model,
            base,
            labels,
            initial=initial,
            chain=chain,
            state_rewards=state_rewards,
            pair_rewards=pair_rewards,
        )
        exts = ",".join(f.suffix[1:] for f in files)
        vec, strat, aut = Path(d) / "values.txt", Path(d) / "strategy.txt", Path(d) / "aut.hoa"
        opts = ["-explicit", "-pf", prop, "-exportvector", str(vec)]
        if strategy:
            opts += ["-exportstrat", f"{strat}:type=indices,states=false"]
            opts += ["-exportpropaut:hoa", str(aut)]
        if method is not None:
            opts.append(METHODS[method])
        if epsilon is not None:
            opts += ["-epsilon", repr(float(epsilon))]
        if max_iterations is not None:
            opts += ["-maxiters", str(int(max_iterations))]
        if java_memory is not None:
            opts += ["-javamaxmem", java_memory]
        opts += list(extra)
        t0 = time.perf_counter()
        res = subprocess.run(
            [exe, "-importmodel", f"{base}.{exts}", *opts],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        seconds = time.perf_counter() - t0
        out = res.stdout + res.stderr
        errors = [x for x in out.splitlines() if x.startswith("Error")]
        if res.returncode != 0 or errors or not vec.exists():
            raise PrismError("\n".join(errors) or f"PRISM failed ({res.returncode}): {out[-2000:]}")
        values = _read_vector(vec, model.n_states)
        found = None
        if strategy:
            if not strat.exists():
                raise PrismError("PRISM returned no strategy for this property")
            found = read_strategy(strat, model, aut.read_text() if aut.exists() else None)
    return PrismResult(
        values=values,
        value=values[int(initial)].item(),
        strategy=found,
        bracketed=method == "interval",
        seconds=seconds,
        warnings=[x for x in out.splitlines() if x.startswith("Warning")],
        log=out,
        command=opts,
    )
