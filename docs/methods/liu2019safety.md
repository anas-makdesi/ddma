# Changes that are announced (Liu and Ozay 2019)

**Source:** `liu2019safety` (Liu and Ozay, "Safety control with preview automaton", CDC 2019; read in full as arXiv:1907.04935v2).
Theory register: [R-0409](../theory/R-0409.md). **Code:** {class}`ddma.core.PreviewAutomaton`, {mod}`ddma.methods.preview_control`; reproduction `reproductions/cdc2019_liu.py`; tests `tests/test_preview_control.py`. Roadmap M2.95.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because no shared benchmark has changes that are announced.

## What it does

A car sees a hill before it is on it. A machine reports that it will change its tool in two steps. The system has several **modes**, and somebody else picks the mode. What is promised is:

- which mode can follow which;
- the **notice** $a_{mm'}$: the change from $m$ to $m'$ is announced at least so many steps ahead (0: not at all, the new mode is seen when it is there);
- the **least stay** $h_m$: a mode lasts at least so many steps.

ddma finds the states from which a controller can keep the system safe for ever, whatever the changes and disturbances are, as long as the promises are kept. It also gives the controller.

## Example by hand

Two modes, $x^+ = 2x + u$ and $x^+ = 2x + u + 1$, with $|u| \le 2$. Safe is $|x| \le 3$.

**The mode is never seen.** To stay in $[l, r]$ for both modes, one input must work for both: $2r + u + 1 \le r$ and $2l + u \ge l$. With $u = -2$ at the right end, $r = 1$. With $u = 2$ at the left end, $l = -2$. Result: $[-2, 1]$.

**The mode is seen, a change is announced 0 or 1 step ahead.** Both waiting states of the two modes must be able to go on. Mode 1 alone can stay in $[-2, 2]$, mode 2 alone in $[-3, 1]$. States that both can handle: $[-2, 1]$.

- In mode 1, when a change to mode 2 may come next, the next state must lie in $[-2, 1]$ with 0 notice: $2x - 2 \le 1$ gives $x \le 1.5$, and $2x + 2 \ge -2$ gives $x \ge -2$. A start in mode 1 is safe in $[-2, 1.5]$.
- In mode 2, $2x + 1 - 2 \le 1$ gives $x \le 1$, and $2x + 1 + 2 \ge -2$ gives $x \ge -2.5$. A start in mode 2 is safe in $[-2.5, 1]$.
- With 1 step of notice, a start in mode 1 must still be able to wait, $2x + 2 \ge x$, so $x \ge -2$. When the change is announced, the next state must be a safe start of mode 2, so $2x - 2 \le 1$ again. The result is the same.

**A change is announced earlier.** Then a state near the border has time to go back:

| least notice (stay 1) | start in mode 1 | start in mode 2 |
|---|---|---|
| 0 or 1 | $[-2, 1.5]$ | $[-2.5, 1]$ |
| 2 | $[-2, 1.75]$ | $[-2.75, 1]$ |
| 3 | $[-2, 1.875]$ | $[-2.875, 1]$ |

Each further step of notice brings half of what is left to the limits 2 and $-3$. In this example one step of notice brings nothing over seeing the mode when it is there: the gain from $[-2, 1]$ comes from knowing the present mode.

```python
from ddma.core import Box, LinearSystem, PreviewAutomaton
from ddma.methods.preview_control import preview_safe_sets

X, U = Box([-3.0], [3.0]), Box([-2.0], [2.0])
modes = [LinearSystem([[2.0]], [[1.0]], X, U, c=[c]) for c in (0.0, 1.0)]
promise = PreviewAutomaton(2, {(0, 1): 2, (1, 0): 2}, stay=1)
sets = preview_safe_sets(modes, promise, X)
box = sets.start[0].box_hull()
print(box.lo.round(3), box.hi.round(3))  # [-2.] [1.75]

controller = sets.controller()
controller.step([1.7], mode=0, prefer=[-1.9])  # nothing announced; the next state is 1.5
controller.step([1.5], mode=0, notice=(1, 2))  # "mode 1 in two steps"
```

`step` raises {class}`~ddma.core.PreviewBroken` when a promise is broken (a change that was not announced in time, a mode left too early). From then on nothing is proven. `sets.controller(entered=False)` starts in the middle of a mode, from the sets `waiting`.

**Two kinds of models.** Linear systems with bounded disturbances: the sets are polytopes. Finite models on common cells, one per mode, for example models that ddma learned from data: the sets are sets of cells, and the largest ones for these models. The guarantee then carries over to the real system like that of a safety controller.

## What is wrong or unclear in the source

- **Algorithm 2 misses a safe set.** When none of the changes out of a mode is announced ($a_{mm'} = 0$, which Def. 1 allows), line 9 looks for a set that the mode can stay in, but does not ask that it is safe *in this mode*. Example: in mode 1 state $A$ leads to $B$, and $B$ is not safe there. In mode 2 $B$ leads to $A$, and both are safe there. The printed algorithm calls $A$ a safe start in mode 1, although the next state is $B$. The right answer is that no start is safe. The proofs of Lemmas 1 and 2 have the same gap. ddma adds the safe set. As soon as one change out of the mode is announced at least one step ahead, or when all modes have the same safe set, nothing is missing. So the results of the paper's own examples are not affected.
- **One step too many in Def. 2.** Its condition (3) asks for a stay of at least $H + 1$ steps. The text around it and Algorithm 2 use a stay of at least $H$. ddma uses $H$.
- **How much a notice brings.** The paper compares only with a controller that does not know the present mode. In its cruise control example the present grade alone, with no notice at all, already makes the whole safe set safe. In lane keeping, with the car used here, most of the gain has the same reason (table below).

## Reproduction (`reproductions/cdc2019_liu.py`)

| | source | ddma |
|---|---|---|
| Exs. 3 and 4, no notice; notice 1 | none; $\{s_1\}$, $\{s_2\}$ | the same |
| cruise control, grade unknown | none | none |
| cruise control, notice 1, stay 2 | the whole safe set | the whole safe set; also with notice 0, stay 1 |
| lane keeping, rounds for (notice, stay) = (1, 2), (2, 2), (1, 1), (5, 5) | 4, 4, 5, 3 | 4, 4, 6, 3 |
| lane keeping, inclusions of the sets of mode 2 (Figs. 6 and 7) | no knowledge, (1, 2), (2, 2); no knowledge, (1, 1), (1, 5): each in the next | the same |
| (2, 2) against (1, 2) | visibly larger (Fig. 6) | equal to the printed digits |
| (5, 5) against (1, 5) | equal for modes 2 to 4, slightly larger for 1 and 5 | equal for all modes up to $10^{-5}$ |

The numbers of the car in lane keeping are cited, not printed, and the cited paper could not be opened. ddma uses two cars from other papers on lane keeping (`xu2018correctness`, Table I; `chou2018using`, Table 2) and the sampling period of 0.1 s of the other example, which explains why the numbers and the last two rows can differ. Shares of the safe set (car 1, second of the five ranges of curvature):

| what the controller knows | share |
|---|---|
| not the curvature | 91.30 % |
| the present range (notice 0, stay 1) | 93.51 % |
| notice 1, stay 1 | 93.51 % |
| notice 1, stay 2 | 93.85 % |
| notice 5, stay 5 | 93.95 % |

## Limits

- The controller measures the state exactly and sees the mode before it picks its input.
- For linear systems every step must have a little room to spare (`margin`). Where safety has none, starts are missed, sometimes all of them: $x^+ = u + w$ with $|w| \le 1$ keeps $|x| \le 1$ only exactly at the limit, and ddma finds nothing. A set that shrinks very slowly ends in an error after `max_rounds` rounds. The sets are computed in floating point. Every step is checked again at the end with room to spare. This is not a proof in exact arithmetic.
- The number of rows of a polytope can grow quickly. Tried with 4 states and 1 input, and with 2 states and 2 inputs.
- A notice that comes earlier than promised is used only from the promised time on, as in the source (Thm. 1 there: only the least notice counts).
- Later work by the same authors asks how much a longer notice of a *disturbance* can still bring (`liu2021value`, `liu2024quantifying`). It is not part of ddma.
