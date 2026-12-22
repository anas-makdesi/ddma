# Signals, behaviours and history states

This page covers relations between *behaviours* (sequences of outputs) instead of states:
signals as objects, behaviour inclusion and its check on finite systems, and finite
abstractions whose states are the last few outputs. Core change CR-1 (requirement 2 of the
core requirements). The results behind it are [R-0059](../theory/R-0059.md) (published) and
R-0060 (new, unproven); the symbols are on the [Concepts](../getting-started/concepts.md)
page.

## Signals

A signal is a finite sequence of outputs $y_0, y_1, \dots, y_K$ with time stamps
$t_0 < \dots < t_K$ (the steps $0, \dots, K$ when none are given) and, optionally, the inputs
applied in between: {class}`ddma.core.Signal`. `Signal.of_states(system, states)` reads a run
through a system's output map; `prefix` and `window` cut a signal.

Two signals are compared at the same instants:
$d(y, y') = \sup_k \rho(y_k, y'_k)$, the largest output gap
({func}`ddma.core.signal_distance`; Girard and Pappas 2007, Sec. 4.1). Two signals with
different time stamps are refused: distances that allow a small mismatch in timing (one
signal a step late) belong to the later thread on durations (CR-7). With `match_inputs=True`
two signals with different inputs are infinitely far apart, as in Girard and Pappas' distance
between external trajectories.

## Behaviour inclusion

The behaviour $\mathcal{B}^\omega(T)$ of a system is the set of output sequences of its
infinite runs from initial states (Tabuada 2009, Def. 1.4). $T_c$ is behaviourally included in
$T_a$ when $\mathcal{B}^\omega(T_c) \subseteq \mathcal{B}^\omega(T_a)$ (Def. 4.1), and within
$\varepsilon$ when every behaviour of $T_c$ is within $\varepsilon$ of one of $T_a$ in the
distance above. It is the relation kind `behaviour_inclusion`: it has no witness (it relates
behaviours, not states), compares outputs by `Equal` or a `Distance`, and transfers
verification answers: a specification on infinite output sequences that $T_a$ satisfies
holds for $T_c$ (with $\varepsilon > 0$, the specification shrunk by $\varepsilon$). Only
infinite runs count: if $T_c$ can block, a state it reaches only on runs that end is not
constrained, so for "every reachable output stays safe" use `horizon=N` or a simulation.

{func}`ddma.core.behaviour_inclusion` decides it for two finite systems and returns a
shortest counterexample signal when it fails:

```python
from ddma.core import behaviour_inclusion, Distance, Precision

r = behaviour_inclusion(T_c, T_a)  # exact
r = behaviour_inclusion(T_c, T_a, Distance(), Precision(0.5))  # within 0.5
r.holds, r.counterexample  # Signal or None
```

It first removes the concrete states from which no infinite run starts (they produce no
infinite behaviour), then compares finite behaviours, which for a finite $T_a$ decides
inclusion of infinite ones (Baier and Katoen 2008, Thm. 3.30; with a distance or input labels,
R-0060). `horizon=N` compares the finite behaviours with at most $N$ steps instead.
The search can visit up to $|Q_c| \cdot 2^{|Q_a|}$ pairs (the problem is hard in general); it is
fast when the outputs of $T_a$ tell its states apart.

For a concrete system with infinitely many states (a model or a plant), test its signals:
{func}`ddma.core.admits` says whether a finite system can produce a signal (exactly or within
$\varepsilon$) and where it fails. One signal that is not admitted refutes the inclusion,
provided the run it comes from can go on for ever (a non-blocking plant).

A simulation relation implies behaviour inclusion (Tabuada 2009, Prop. 4.9):
{func}`ddma.core.as_behaviour_inclusion` turns a simulation record into a behaviour-inclusion
record, and {func}`ddma.core.compose` chains two behaviour-inclusion steps (precisions add).
The converse fails: the two fare machines of Tabuada's Example 4.3 have the same behaviours,
but $S_a$ is not simulated by $S_b$ (his Example 4.10).

## History states

A finite abstraction may remember the last $l$ outputs instead of a cell of the state
space. {func}`ddma.core.history_abstraction` builds the system whose states are the output
strings of length at most $l$ and whose output is the last of them (Moor and Raisch 1999,
Thm. 12: it realises the strongest $l$-complete approximation of the behaviour). From a
finite system it returns an abstraction record with the guarantee
$\mathcal{B}^\omega(T) \subseteq \mathcal{B}^\omega(T_{hist})$; a longer memory never gives
more behaviours (their Cor. 11 for $X_0 = X$; for other initial sets R-0060). From observed signals it builds the same kind of system but
with no guarantee for signals not observed.

**Example: the two-zone thermal cell** (`examples/history_thermal.py`). Each zone of the
benchmark `thermal_two_zone` is read only as cold, fine or hot, so a reading is one of 9
pairs, and the state of the abstraction is the last $l$ readings. Built from 200 simulated
runs of 50 steps and tested on 200 fresh runs:

| $l$ | states | observed windows of $l + 1$ readings | fresh runs admitted |
|---|---|---|---|
| 1 | 9 | 27 | 199 / 200 |
| 2 | 36 | 38 | 190 / 200 |
| 3 | 73 | 54 | 183 / 200 |

A longer memory gives a finer abstraction, but built from the same data it rejects more
fresh runs: it needs more data to cover the behaviour. The thresholds $\pm 0.5$ are a choice
of this example. A certified history abstraction of this plant needs the windows of all its
behaviours, for example from a finite abstraction of the plant (then the chain of the two
inclusions holds) or from a data bound with a confidence level: with random runs of a deterministic system
{mod}`ddma.methods.random_exploration` gives one, with inputs in the history, for most start states
({doc}`Coppola, Peruffo and Mazo 2026 </methods/coppola2026datadriven>`). The bound of
Banse et al. 2025 is not built yet.

{func}`ddma.methods.memory_markov.memory_markov_model` adds to the same windows how often each
occurs, which gives a Markov chain ({doc}`../methods/banse2023datadriven`; no guarantee).

## Reproduction

`reproductions/book2009_tabuada_behaviours.py` recomputes Tabuada 2009, Example 4.3 (the two
fare machines of Figs. 4.1-4.2 are behaviourally equivalent; Example 4.10: $S_a$ is not
simulated by $S_b$; ddma adds that $S_b$ is simulated by $S_a$) and Fig. 1.2 (a blocking system whose
infinite behaviour is not empty). Moor and Raisch 1999 has no numerical example.

## What is not covered yet

- Timing mismatches between signals (CR-7), costs along signals (CR-5), controllers that read
  histories of measured outputs (CR-6), contracts as sets of signals (CR-9).
- Inputs as part of the history symbols (Moor and Raisch, Sec. 4, $W = U \times Y$), and
  confidence levels for history abstractions built from data.
- A MATLAB counterpart.
