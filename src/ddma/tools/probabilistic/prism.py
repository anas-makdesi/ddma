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
- :func:`check_readings` asks PRISM for the best probability of a goal within N steps when the
  controller sees only noisy readings (:class:`~ddma.core.ReadingModel`), as bounds on both
  sides (:class:`PrismReadingBounds`).

**Properties** are PRISM's own strings, with labels in double quotes, for example
``'Pmaxmin=? [ !"unsafe" U "goal" ]'`` or ``'Pmaxmin=? [ G F "goal" ]'``. On an interval MDP
the first of the two words is for the strategy and the second for the probabilities inside the
intervals: ``Pmaxmin`` is the robust value (the strategy maximises, the probabilities are the
worst case, chosen anew at each step). PRISM reads a single ``Pmax`` as ``Pmaxmax``, the
*best* case, so :func:`check` refuses single words there. An interval Markov chain has no
strategy: ``Pmin`` and ``Pmax`` are its lowest and highest value. A bound such as
``P>=0.9 [...]`` asks whether *every* strategy (and every probability in the intervals) meets
it, so it is not the question whether a good controller exists; ask for ``Pmaxmin=?`` then.

**What PRISM does not do, and what this module does about it** (source of PRISM 4.12,
``explicit/UMDPModelChecker.java`` and ``explicit/IMDPSimple.java``):

- Interval models whose lower bound is 0 on a transition with a positive upper bound are
  refused by PRISM for next, until, reachability and temporal-logic queries, with and without
  step bounds. :func:`check` refuses them for every query, before starting PRISM. Raising the
  bound to a small positive number is *not* a safe repair: with a self-loop that may have
  probability 1, any positive bound on leaving changes the worst-case reachability
  probability from 0 to 1.
- Interval models are solved by value iteration, which stops when two iterates are close;
  this gives no bound on the error (`baier2017ensuring`, Sec. 1, for ordinary MDPs). The same
  holds for the default method on ordinary MDPs. ``method="interval"`` (interval
  iteration) brackets the value, for probabilities and reachability rewards of ordinary
  models. Step-bounded queries are exact up to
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
    "PrismReadingBounds",
    "PrismResult",
    "PrismStrategy",
    "check",
    "check_readings",
    "prism_binary",
    "prism_version",
    "read_model",
    "read_strategy",
    "write_model",
]

#: PRISM's options for the solution methods
METHODS = {"value": "-valiter", "gauss-seidel": "-gs", "interval": "-ii"}
_BUILTIN = ("init", "deadlock")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_QUERY = r"\b[PR]\s*(?:\{[^}]*\}\s*)?"
_ONE_WORD = re.compile(_QUERY + r"(?:min|max)\s*=\s*\?")
_TWO_WORDS = re.compile(_QUERY + r"(?:min|max)(?:min|max)\s*=\s*\?")
#: every P, R or S operator, with a bound or a query
_OPERATOR = re.compile(r"\b[PRS]\s*(?:\{[^}]*\}\s*)?(?:min|max)*\s*[=<>]")
_LONG_RUN = re.compile(r"\bS\s*[=<>]|\[\s*S\s*\]")
_LOWER_STEP_BOUND = re.compile(r"[FGUW]\s*(?:>|=\s*[^?\s]|\[)")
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
    interval: bool | None = None,
    state_rewards=None,
    pair_rewards=None,
) -> list[Path]:
    """Write ``model`` as PRISM explicit files next to ``path`` (without extension) and
    return the files written.

    ``labels``: ``{name: states}`` with a Boolean mask or state indices; ``initial``: the
    initial state (PRISM's label ``init``); ``chain=True`` writes a Markov chain;
    ``interval=True`` writes an interval model even when ``lower == upper`` everywhere;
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
    interval = _is_interval(model) or bool(interval)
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
        if Path(b).is_dir():  # finds prism.bat on Windows
            return shutil.which("prism", path=b)
        return b if Path(b).is_file() else None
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

    ``kind`` says what the memory is: ``"none"`` (``memory`` is ``None``; unbounded
    reachability), ``"steps"`` (the number of steps taken so far; step-bounded properties) or
    ``"automaton"`` (the state of the automaton PRISM built for the formula). To run the
    strategy, start with :meth:`first_memory`, take :meth:`pair_at`, and after each step
    update with :meth:`next_memory`."""

    state: np.ndarray
    memory: np.ndarray | None
    choice: np.ndarray
    pair: np.ndarray
    kind: str = "none"
    first: np.ndarray | None = None  # automaton: memory per start state
    moves: dict = field(default_factory=dict)  # automaton: (memory, next state) -> memory

    def __post_init__(self):
        memory = np.zeros_like(self.state) if self.memory is None else self.memory
        self._pairs = {
            (s, m): j for s, m, j in zip(self.state.tolist(), memory.tolist(), self.pair.tolist())
        }

    def first_memory(self, state: int) -> int:
        """Memory value of a run that starts in ``state``."""
        return int(self.first[state]) if self.kind == "automaton" else 0

    def next_memory(self, memory: int, next_state: int) -> int:
        """Memory value after a step that ends in ``next_state``."""
        if self.kind == "automaton":
            return self.moves[memory, int(next_state)]
        return memory + 1 if self.kind == "steps" else 0

    def pair_at(self, state: int, memory: int = 0) -> int:
        """Pair to use in ``state`` with ``memory``; ``-1`` where PRISM fixed nothing (any
        pair will do, or the property is already decided)."""
        return self._pairs.get((int(state), int(memory)), -1)

    def pair_of_state(self, n_states: int) -> np.ndarray:
        """Pair per state (``-1`` where nothing is fixed) of a strategy without memory."""
        if self.memory is not None:
            raise ValueError("the strategy has memory: use pair_at")
        out = np.full(n_states, -1, np.int64)
        out[self.state] = self.pair
        return out


@dataclass
class PrismResult:
    """Result of :func:`check`. ``values``: one entry per state (float; bool for a property
    with a bound such as ``P>=0.9 [...]``); ``value``: the entry of the initial state;
    ``bracketed``: whether PRISM bounded the error of its numbers (interval iteration, up to
    rounding);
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


def _read_product(states, transitions, n: int):
    """Memory of an automaton strategy from PRISM's product of model and automaton: the
    memory per start state, and ``{(memory, next state): next memory}``.

    PRISM numbers the product's initial states first, one per model state in order (all
    states are of interest because :func:`check` asks for all values;
    ``explicit/LTLModelChecker.java``, ``constructProductModel``)."""
    _, lines = _data_lines(states)
    memory, state = [], []
    for line in lines[1:]:  # the first names the variables: automaton state, model state
        m = re.fullmatch(r"\d+:\((\d+),(\d+)\)", line)
        if not m:
            raise PrismError(f"unexpected product state {line!r}")
        memory.append(int(m.group(1)))
        state.append(int(m.group(2)))
    if state[:n] != list(range(n)):
        raise PrismError("PRISM's product does not start with one state per model state")
    moves: dict[tuple[int, int], int] = {}
    _, lines = _data_lines(transitions)
    for line in lines[1:]:
        i, _, j = (int(x) for x in line.split()[:3])
        if moves.setdefault((memory[i], state[j]), memory[j]) != memory[j]:
            raise PrismError("the memory of the strategy is not determined by the next state")
    return np.array(memory[:n], np.int64), moves


def read_strategy(path, model: IntervalMDPModel, product=None) -> PrismStrategy:
    """Read a strategy file written by PRISM with ``-exportstrat
    <file>:type=indices,states=false`` (lines ``state=choice`` or ``state,memory=choice``).
    ``product``: the files of ``-exportprodstates`` and ``-exportprodtrans`` when the memory
    is an automaton state; without them the memory counts steps."""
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
    if product is not None:
        first, moves = _read_product(*product, model.n_states)
        return PrismStrategy(s, mem, k, ptr[s] + k, "automaton", first, moves)
    if mem.size and mem[0] >= 0:
        return PrismStrategy(s, mem, k, ptr[s] + k, "steps")
    return PrismStrategy(s, None, k, ptr[s] + k)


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
    ``strategy=True`` also returns an optimal strategy (for a bound such as ``P>=0.9`` the
    strategy that does worst). ``method``: ``"value"``, ``"gauss-seidel"`` or ``"interval"``
    (interval iteration, ordinary models only; brackets the value; PRISM refuses it for some
    queries, such as total rewards), default PRISM's choice; ``epsilon``: threshold of the
    stopping test (PRISM's default 1e-6, relative); ``max_iterations``: PRISM gives up with
    an error after 10000 by default; ``java_memory``: Java heap, such as ``"4g"``; ``extra``:
    further PRISM options. Runs PRISM's explicit engine in its own
    process; raises :class:`PrismError` when PRISM reports an error and ``ValueError`` for
    the inputs named in the module text."""
    _check_chain(model, chain)
    bare = re.sub(r'"[^"]*"', '""', prop)  # without label names
    one, two = bool(_ONE_WORD.search(bare)), bool(_TWO_WORDS.search(bare))
    if chain and two:
        raise ValueError(
            "a chain has no strategy: write Pmin=? or Pmax=? for the lowest or highest value "
            "of an interval chain"
        )
    # a query for intervals is also answered when every interval happens to be a point
    interval = _is_interval(model) or (one if chain else two)
    if interval:
        if one and not chain:
            raise ValueError(
                "an interval model needs two words, strategy then probabilities, such as "
                "Pmaxmin=? (robust) or Pmaxmax=? (best case); PRISM reads Pmax=? as Pmaxmax=?"
            )
        zero = _zero_lower(model)
        if zero.size:
            raise ValueError(
                f"{zero.size} transitions have lower bound 0 and a positive upper bound (the "
                f"first is number {int(zero[0])}); PRISM does not check such interval models"
            )
        if method == "interval":
            raise ValueError("PRISM has no interval iteration for interval models")
    if method == "interval" and _LONG_RUN.search(bare):
        raise ValueError("PRISM ignores interval iteration for long-run (S) properties")
    if method is not None and method not in METHODS:
        raise ValueError(f"method must be one of {sorted(METHODS)}")
    if strategy and chain:
        raise ValueError("a chain has no strategy")
    if strategy and (len(_OPERATOR.findall(bare)) != 1 or "filter" in bare):
        raise ValueError("a strategy needs a property with a single P or R operator")
    if strategy and _LOWER_STEP_BOUND.search(bare):
        raise ValueError("strategies for lower step bounds such as F>=2 are not read")
    exe = _require_binary()
    with tempfile.TemporaryDirectory(dir=workdir) as d:
        base = Path(d) / "model"
        files = write_model(
            model,
            base,
            labels,
            initial=initial,
            chain=chain,
            interval=interval,
            state_rewards=state_rewards,
            pair_rewards=pair_rewards,
        )
        exts = ",".join(f.suffix[1:] for f in files)
        vec, strat = Path(d) / "values.txt", Path(d) / "strategy.txt"
        product = Path(d) / "product.sta", Path(d) / "product.tra"
        opts = ["-explicit", "-pf", prop, "-exportvector", str(vec)]
        if strategy:
            opts += ["-exportstrat", f"{strat}:type=indices,states=false"]
            opts += ["-exportprodstates", str(product[0]), "-exportprodtrans", str(product[1])]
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
            found = read_strategy(strat, model, product if product[0].exists() else None)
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


# ------------------------------------------------------------------------ noisy readings
#: PRISM's stopping threshold, passed on explicitly
_POMDP_STOP = 1e-6


@dataclass
class PrismReadingBounds:
    """Bounds from PRISM on the largest probability of success with noisy readings, averaged over
    the starting probability: some plan reaches ``lower``, none exceeds ``upper`` (up to rounding).
    PRISM stops iterating when a sweep changes no value by more than 1e-6. The later sweeps change
    no more than that each, and at most ``horizon`` + 1 of them matter, so ``upper`` is PRISM's
    number plus (``horizon`` + 1) 1e-6.
    ``seconds`` and ``log`` as in :class:`PrismResult`."""

    lower: float
    upper: float
    seconds: float
    log: str = ""


def _unfolded(model, won, lost, at_end, horizon: int, start):
    """The partially observable model of PRISM for ``horizon`` steps: rows ``(state, choice,
    [(next state, probability)])`` and the observation of each state.

    PRISM's observation is a function of the state and its queries have no step bound, so a state
    is (step, state of the model, last reading), and the step and the reading are observed. State
    0 draws the start; 1 and 2 are the good and the bad end, both observed. That a decided run
    shows at once changes nothing: the inputs after it do not matter."""
    n_readings, one_reading = model.n_readings, np.zeros((model.n_states, model.n_readings))
    one_reading[:, 0] = 1.0
    number, seen, rows = {}, [0, 1, 2], []

    def after(law, readings, k):
        """Next states for a law of the hidden state (its missing mass is lost) and what is read."""
        good = law[won].sum() + (law @ (at_end * ~won * ~lost) if k == horizon else 0.0)
        out = {1: good} if good > 0 else {}
        if k < horizon:
            joint = (law * ~won * ~lost)[:, None] * readings
            for q, y in zip(*np.nonzero(joint)):
                key = (k, int(q), int(y))
                if key not in number:
                    number[key] = len(seen)
                    seen.append(3 + k * n_readings + int(y))
                out[number[key]] = float(joint[q, y])
        rest = 1.0 - sum(out.values())
        if rest > 1e-15:
            out[2] = rest
        return sorted(out.items())

    first = one_reading if model.first is None else model.first.bounds(0)[0]
    rows.append((0, 0, after(np.asarray(start, float), first, 0)))
    rows += [(1, 0, [(1, 1.0)]), (2, 0, [(2, 1.0)])]
    done = 0
    while done < len(number):
        for (k, q, _), s in list(number.items())[done:]:
            done += 1
            for p in range(model.n_inputs):
                law = model.transitions.row(q * model.n_inputs + p)  # zeros where not enabled
                rows.append((s, p, after(law, model.readings.bounds(p)[0], k + 1)))
    return rows, seen


def check_readings(
    model,
    horizon: int,
    start,
    *,
    safe=None,
    target=None,
    avoid=None,
    resolution: int = 10,
    java_memory: str | None = None,
    timeout: float | None = None,
    workdir=None,
) -> PrismReadingBounds:
    """The largest probability, over all controllers that see only the readings, of staying in
    ``safe`` for ``horizon`` steps, or of reaching ``target`` within them without entering ``avoid``
    (masks), with the starting probability ``start``. An outside check of
    :mod:`ddma.synthesis.noisy_readings`.

    ``model``: a :class:`~ddma.core.ReadingModel` whose probabilities are all exactly known;
    PRISM 4.12 builds models with intervals but does not solve them when the state is hidden.
    ``resolution``: PRISM's grid on the probabilities of the state (``-gridresolution``); a larger
    one brings the bounds closer. The time grows quickly with the steps and states (the model is
    written out for every step)."""
    if not model.one_law:
        raise ValueError("PRISM solves models with noisy readings only for exact probabilities")
    if (safe is None) == (target is None) or (safe is not None and avoid is not None):
        raise ValueError("give either safe, or target (and avoid)")
    if horizon is None or horizon != int(horizon) or horizon < 0:
        raise ValueError("horizon must be a non-negative integer")
    n = model.n_states
    start = np.asarray(start, float)
    if start.shape != (n,) or not np.all(start >= 0) or abs(start.sum() - 1) > 1e-9:
        raise ValueError(f"start must hold {n} probabilities that sum to 1")

    def mask(a, name):
        a = np.asarray(a, bool)
        if a.shape != (n,):
            raise ValueError(f"{name} must be a mask with {n} entries")
        return a

    if safe is not None:
        lost, won = ~mask(safe, "safe"), np.zeros(n, bool)
        at_end = np.ones(n)
    else:
        lost = np.zeros(n, bool) if avoid is None else mask(avoid, "avoid")
        won = mask(target, "target") & ~lost
        at_end = np.zeros(n)
    exe = _require_binary()
    rows, seen = _unfolded(model, won, lost, at_end, int(horizon), start)
    seen = np.unique(seen, return_inverse=True)[1].ravel()  # numbered without gaps
    size = sum(len(r) for _, _, r in rows)
    with tempfile.TemporaryDirectory(dir=workdir) as d:
        base = Path(d) / "model"
        with open(f"{base}.tra", "w") as f:
            f.write("# Transitions (POMDP)\n")
            f.write(f"{seen.size} {len(rows)} {size} {seen.max() + 1}\n- - 0 - {seen[0]}\n")
            for s, k, row in rows:
                f.writelines(f"{s} {k} {t} {float(p)!r} {seen[t]}\n" for t, p in row)
        Path(f"{base}.lab").write_text('0="init" 1="deadlock" 2="good"\n0: 0\n1: 2\n')
        opts = ["-explicit", "-pf", 'Pmax=? [ F "good" ]', "-gridresolution", str(int(resolution))]
        opts += ["-epsilon", repr(_POMDP_STOP)]
        if java_memory is not None:
            opts += ["-javamaxmem", java_memory]
        t0 = time.perf_counter()
        res = subprocess.run(
            [exe, "-importmodel", f"{base}.tra,lab", *opts],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        seconds = time.perf_counter() - t0
    out = res.stdout + res.stderr
    errors = [x for x in out.splitlines() if x.startswith("Error")]
    found = re.findall(r"^Result bounds: \[([^,\]]+),([^\]]+)\]", out, re.M)
    if res.returncode != 0 or errors or not found:
        raise PrismError("\n".join(errors) or f"PRISM failed ({res.returncode}): {out[-2000:]}")
    lower, upper = map(float, found[-1])
    upper = min(1.0, upper + (int(horizon) + 1) * _POMDP_STOP)
    return PrismReadingBounds(lower, upper, seconds, out)
