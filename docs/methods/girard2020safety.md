# Finite models without a grid: the last modes as states (Zamani et al. 2017, Girard and Gössler 2020)

**Sources:** `girard2020safety` (Girard and Gössler, Acta Informatica 57, 2020, read in the journal
version); `zamani2017scalable` (Zamani, Tkachev and Abate, Discrete Event Dynamic Systems 27(2), 2017,
read as arXiv:1602.01358v1); `zamani2015switched` (Zamani, Abate and Girard, Automatica 55, 2015),
Sec. 5.3. The tool QUEST (`jagtap2017quest`) implements the models of the second source; its paper has no
open copy and was not read.
**Code:** {mod}`ddma.methods.adaptive_sequences`, {mod}`ddma.methods.input_sequences`; tests
`tests/test_adaptive_sequences.py`, `tests/test_input_sequences.py`; reproductions
`reproductions/acta2020_girard.py`, `reproductions/jdeds2017_zamani.py`.
**Theory:** [R-0150](../theory/R-0150.md).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.adaptive_sequences.safety`), for safety tasks on switched systems with
  affine modes that forget their start state fast.

## System class

A switched system $x^+ = F_p(x)$ with modes $p = 1, \dots, m$, for example a sampled system
$\dot x = A_p x + b_p$, without disturbance. All modes contract the same distance
$V(x, y) = \|x - y\|_P$ by a factor $f < 1$ per period.

## Idea

Such a system forgets where it started. After some periods its state depends almost only on the last
modes. So the last modes can serve as the state of the finite model, and no grid is needed. The number
of states does not grow with the dimension; it grows with the number of modes and the length of the
sequences.

- **One length** (Zamani et al.): all sequences have $N$ modes, $m^N$ states. A longer $N$ gives a better
  precision.
- **Different lengths** (Girard and Gössler): a short sequence stands for a large set of states, a longer
  one for a part of it. The search for a safe controller starts with short sequences and makes them
  longer only where they are not precise enough. Most of the model is never built.

```python
import numpy as np
from ddma.benchmarks import road_girard as road
from ddma.core import Box
from ddma.methods.adaptive_sequences import (
    SwitchingRule,
    adaptive_safety_controller,
    adaptive_sequences,
)
from ddma.methods.switched_symbolic import affine_flow, switched_certificate

flows = [affine_flow(road.A, b, road.TAU) for b in road.OFFSETS]  # modes 1 to 4
cert = switched_certificate([road.A] * 4)
x_s = road.benchmark().setup["source_state"]
model = adaptive_sequences(
    flows, cert, x_s, min_depth=5, max_depth=10, tau=road.TAU, exact_flow=True
)
rule = SwitchingRule.without_modes(4, [1])  # never both lights red
ctrl = adaptive_safety_controller(model, Box([0] * 5, [32] * 5), rule=rule, start=x_s)
ctrl.lengths  # shortest and longest sequence that it needs
ctrl.plan(x_s, 20)  # the next 20 modes, from the start state alone
```

## Guarantee

From every state in the set of a start sequence, the real system stays in the safe box at all sampling
times. The status is `published` for continuous time, affine modes with their true flows and $N_1 \ge 2$, otherwise
`new_unproven` (the discrete-time version of the argument is elementary, see R-0150). Nothing is said
about the time between two samples.

- **Limits on the switching**, such as "no light is red twice in a row", are a small automaton
  ({class}`~ddma.methods.adaptive_sequences.SwitchingRule`).
- **Plans without measuring.** Each mode has one successor in the model, so the modes of a whole run can
  be fixed at the start ({meth}`~ddma.methods.adaptive_sequences.AdaptiveSafetyController.plan`).
- **Reaching a target** works with sequences of one length
  ({func}`~ddma.methods.input_sequences.sequence_reach_controller`). For different lengths the source
  leaves it open.

## Corrections

- `girard2020safety`, Algorithm 2: as printed, the search gives up some sequences that become controllable
  when they are made longer. It can then miss start states. What it finds is safe. ddma corrects two steps
  ([R-0150](../theory/R-0150.md), "Corrections of the search algorithm").
- `zamani2015switched`, Sec. 6.1: the printed step error for the six rooms is four times too small. With the
  source's condition, the printed precision 1 needs sequences of 26 modes, not 13.
- `zamani2017scalable`, Sec. 6: the printed step error is too small as well; the stated precision still holds.

## When to use it

- **Good for** many state variables, few modes, fast forgetting. The ring road of Girard and Gössler has
  20 state variables and 16 modes. ddma finds a controller from a given start state after looking at 3039
  sequences, in about a second. A grid is out of reach there.
- **Bad for** slow forgetting. The boost converter (`dcdc_boost`) keeps 99.3 % of a difference per period,
  so useful sequences would need hundreds of modes.
- **It wins only near states that the modes themselves lead to**, not on a whole box. On `road_girard`, with
  the settings of the comparison, the certified set is 0.27 % of the state box. Every run ends up near such states, but the time until
  then is not covered by the safety guarantee.
- **Short sequences cost performance.** The option `coarsest=True` keeps the fewest moves. On the road with at
  most 32 vehicles per section, the best throughput is 1.0 with it and 1.44 with `coarsest=False`.

## Reproduction

`reproductions/acta2020_girard.py`: Fig. 6 in 3 to 4 digits (section 5 is drawn 1 % larger), the printed schedules keep their bounds, the
ring road has a controller. The sampling period (10 s) is read off Fig. 6, because the source does not print
it. The numbers of sequences in Table 1 are not reproduced: the start states of the searches are not
printed. `reproductions/jdeds2017_zamani.py`: the road and the six rooms of the first two papers without
noise. See the [reproduction report](../guides/reproduction.md), "Not yet reproduced".

## Comparison (harness)

`ddma.adaptive_sequences.safety` runs on `road_girard`, the only entry whose modes forget fast enough. No
other method of ddma applies to that entry today: lattice models stop at four state variables. Certified set
0.27 % of the box, no violation, about 3 s.

## Related papers

The papers that cite `girard2020safety`, `zamani2017scalable` and `jagtap2017quest` (OpenAlex, December
2026, checked by title and, where one is given, abstract) use the models or extend them to other systems; none reports an error in them.
