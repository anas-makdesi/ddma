# Simpler random systems with a bound for the whole run (Julius and Pappas)

**Source:** `julius2009approximations` (IEEE Trans. Automatic Control 54(6), 2009), Secs. II-V.
**Code:** {mod}`ddma.methods.stochastic_bisimulation`; relation kind `stochastic_simulation_function`;
theory register [R-0110](../theory/R-0110.md), [R-0107](../theory/R-0107.md); reproduction
`reproductions/tac2009_julius.py`.

## Status

- MATLAB: planned (full parity, later stage; the relation kind is in both languages).
- Comparison: planned (the harness has no measure yet for answers that are probabilities; that is
  core thread 5 of wave 6).

## System class

$dx = A x\,dt + \sum_i F_i x\,dB_i + \sum_j R_j x\,dp_j$, $y = C x$: linear, with Brownian noise and
random jumps that both grow with the state, without inputs. Linear systems that switch at random between
several modes (linear stochastic hybrid automata) are written in this form automatically.

## Idea

Replace the system by a simpler one, for example with fewer states, without noise or without jumps. Run
both on the same noise. One function $\phi$ of the two states then bounds how far the outputs ever get
apart, over the whole run, with a probability:

```python
import numpy as np
from ddma import benchmarks
from ddma.methods.stochastic_bisimulation import keep_states, stochastic_bisimulation

plant = benchmarks.get("jump_linear_julius").system  # six states
simple = keep_states(plant, [0, 1, 2, 3])  # the first four
f = stochastic_bisimulation(plant, simple, (np.ones(6), np.ones(4)))
f.level(0.25)  # 3.48: the outputs stay closer than this for ever, with probability 75 %
f.probability(5.0)  # 0.12: probability that the gap ever reaches 5
f.risk_bound(0.05, 5.0)  # 0.17: risk of the plant if the simple system has risk 0.05
```

For a system that switches at random between modes:

```python
from ddma.methods.stochastic_bisimulation import LinearHybridAutomaton, Location, Transition

slow = Location(A=[[-1.0]], C=[[1.0]], F=[[0.1]])
fast = Location(A=[[-2.0]], C=[[1.0]], F=[[0.1]])
switching = LinearHybridAutomaton(
    (slow, fast), (Transition(0, 1, rate=0.5), Transition(1, 0, rate=0.5))
)
one_mode = LinearHybridAutomaton((slow,))
g = stochastic_bisimulation(switching, one_mode, (switching.state(0, [1.0]), [1.0]))
```

## Abstraction and relation

- *Function* (Defs. 2, 5): $\phi(x_c, x_a) = x^\top M x$ with $M \succeq C^\top C$ and an average rate of
  change $\le 0$ (eqs. (39), (40)). $M$ comes from one semidefinite program that makes $\phi$ at
  the start as small as possible.
- *Relation* (kind `stochastic_simulation_function`): the pairs of states with $\phi \le \phi_0$, with precision
  $(\varepsilon, \delta)$, $\delta = \phi_0 / \varepsilon^2$. `f.as_abstraction(probability=0.25)` returns it.

## Guarantee

With probability at least $1 - \phi_0 / \varepsilon^2$ the gap stays below $\varepsilon$ at **all**
times (Thm. 3). So a bound on the risk of the simple system gives one for the original (Thm. 7), and a
goal that the simple system meets with a margin $\varepsilon$ is met by the original, with a probability that is
smaller by at most $\delta$ [elementary]. The guarantee needs exactly known matrices and rates, and a
start with $\phi \le \phi_0$. The numbers hold up to rounding in double precision.

## Differences from the source

- The solver's $M$ misses the two inequalities by its tolerance. ddma repairs this by a small added matrix
  (R-0110, item 5) and checks the result again.
- Several starts at once: the bound then holds for all starts between them (R-0110, item 6).
- The user gives the simpler system, as in the source. Inputs (eq. (38)) are refused, as in the source's computations.
- Pairs of systems that are not stable in mean square are refused, unless the user gives $M$.

## Results in ddma

The percentages are from 400 runs (2000 for the first row), so they can be off by 1 to 2.5 points.

| Quantity | Source | ddma |
|---|---|---|
| 21 frequencies replaced by one, 90 % level, $\alpha = 0.005, 0.01, 0.02$ (Fig. 7) | 0.43, 0.84, 1.58 (read off) | 0.43, 0.84, 1.58; 1.8, 1.5, 2.1 % of the simulated runs exceed them |
| 4 of 6 states, 75 % level (Fig. 2) | 1.53 | **3.48**; 4.5 % of the runs exceed it, 40 % exceed 1.53 |
| no Brownian noise (Fig. 3) | 3.75 | **4.67**; 6.0 % exceed it, 8.0 % exceed 3.75 |
| no jumps (Fig. 4) | 1.52 | **3.99**; 4.2 % exceed it, 27 % exceed 1.52 |
| the printed $M$ of the first case | valid | fails; valid with one sign changed (level 4.11) |

The three levels of Figs. 2 to 4 cannot come from the printed system with the start $(1, \dots, 1)$: ddma's numbers are
the smallest that a quadratic $\phi$ can give there, up to the solver's accuracy. For Fig. 2 the source's line is also
contradicted by simulation, since more than 25 % of the runs cross it. The curves of Fig. 2 begin near
$(0, -2.5)$, which is the output of $(1, 1, 1, 1, 0, 0)$ and not of the stated start, so that start was
probably used there [inferred]; its smallest level is 1.35, which allows 1.53. This does not explain Fig. 3,
whose curves begin at the output of the stated start. The start of Fig. 4 is random and not printed; its plotted run also
begins near the output of $(1, \dots, 1)$.

## Limits

- The bound is one inequality (the probability that a non-negative process passes a level), so it is
  cautious: in the simulations 2 to 6 % of the runs pass a level that allows 10 or 25 %.
- An automaton with $L$ modes gives a semidefinite program with all modes stacked: 3 seconds for 21
  modes with two states.
- Noise that does not vanish at $x = 0$ is refused; in general it needs a time limit
  ({doc}`../guides/random-continuous-time`).
