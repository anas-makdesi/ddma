# Changing a decision when the state has changed (Ding, Hashimoto, Takai 2023)

Source: Ding, Hashimoto and Takai, *Synthesis of event-triggered controllers for SIRS epidemic
models*, Nonlinear Analysis: Hybrid Systems 51, 101437, 2024 (`ding2023synthesis`, read in the
version arXiv:2310.09480v1). Theory register: R-0276 (new) for ddma's version of the finite model,
R-0275 (new, reviewed) for steps that end at an event in general.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.event_steps.reach`, task reach_avoid, on the entry sirs_epidemic, the source's epidemic, and the other reach entries with a Lipschitz matrix).

## The problem

An epidemic with susceptible people $S$, infected people $I$ and immune people $1 - S - I$, as
fractions of the population:

$$\dot S = -uSI + \xi(1 - S - I), \qquad \dot I = uSI - \gamma I .$$

The authorities choose the infection rate $u$ among three levels of measures: 0.26 (none), 0.22,
0.17 (state of emergency). They do not decide by the calendar. They decide again when $I$ has
changed by a threshold $\varepsilon$, which they also choose: 1, 2 or 3 % of the population. The
goal has two parts: first $S \ge 0.45$, $I \le 0.10$ at all times until $S \ge 0.60$,
$I \le 0.05$ is reached, then stay there.

## The finite model

Since $I$ changes by whole multiples of $\eta_I = 0.01$, after the first event $I$ is always a
multiple of 0.01. So a cell need not be a box: it is a short piece of a *line*, $I$ fixed and $S$ in
an interval of length $\eta_S = 0.01$. This gives sharper models than boxes. Only the first cell is a
box. {func}`ddma.methods.event_lines.build_line_abstraction` builds the model (the source's Def. 6).

The reachable states from a cell are bounded by two corners that follow an "embedding" system made of
a decomposition function of the vector field (mixed monotone, the source's Prop. 1). The entry
{mod}`ddma.benchmarks.sirs_epidemic` holds the source's function (9), (10) and a sharper one
(`meyer2021interval`, Prop. 4.1).

{func}`ddma.methods.event_lines.reach_and_stay` then solves the source's two games: first the cells
from which the state can stay in the target, then the cells from which these can be reached.

**What it guarantees.** The closed loop reaches the target after finitely many readings and keeps
in the safe set at all times, also between the readings, if the assumptions in
`LineController.guarantee` hold. One of them is that the numerical integration of the corners is
exact (not proven, so listed as uncertified).

```python
from ddma.benchmarks import sirs_epidemic as sirs
from ddma.core import Box
from ddma.methods.event_lines import build_line_abstraction, reach_and_stay

model = build_line_abstraction(
    sirs.tight_decomposition,
    sirs.SAFE,
    eta=[0.01, 0.01],
    axis=1,
    inputs=[[u] for u in sirs.RATES],
    lines=[1, 2, 3],
    region=Box([0, 0], [1, 1]),
    exists=sirs.exists,
    horizon=300,
)
ctrl = reach_and_stay(model, sirs.SAFE, sirs.TARGET)
u, lines = ctrl.fastest([0.80, 0.085], start=True)  # input, and threshold in lines
days = ctrl.time[model.state_of([0.80, 0.085], start=True)]  # proven time to the target
```

## Where ddma departs from the source

**The source's Theorem 1 has a gap.** Its model has two kinds of steps. Kind (i) ends on the upper
line, kind (ii) on the lower one. For kind (ii) the source means to ask that no run can reach the
upper line first. For kind (i) it does not ask the mirrored question, and then the model can miss the
end of a real run, for the same input and threshold.

*Example.* $\gamma = 0.15$, $\xi = 0.02$, $u = 0.26$, $\eta_S = 0.001$, threshold 0.01, and a safe set
with $S \ge 0.40$. Take the cell $I = 0.03$, $S \in [0.4305, 0.4315]$. Here
$uS - \gamma \approx 0.112 - 0.15 < 0$, so $I$ first falls; later $S$ has grown and $I$ rises.

- From $S = 0.4315$ the lowest value of $I$ is just above 0.02. Then $I$ rises to 0.04, which it
  reaches after 64 days.
- From $S = 0.4305$, $I$ touches 0.02 after 20.5 days. That is an event, so the step ends there.

Both corners of the bounds reach 0.04, so the source's model has the step to $I = 0.04$. It has none
to $I = 0.02$, because the upper corner never gets there. The real run from $S = 0.4305$ ends in a
cell the model does not know. ddma looks at both lines together and gives both successors
(`tests/test_event_lines.py`). On the source's own grid, $\eta_S = 0.01$, and with its own function
(9), (10), no such cell occurs, so its example stands.

*A slip in kind (ii).* The printed test, $\hat\phi_I < \tilde I + \varepsilon$, is about the *lower*
corner (page 16 of the source calls $\phi$ the upper one, against its (8)). It should be about the
upper corner. As printed it would miss a step on the source's own grid: from $S = 0.795$, $I = 0.09$
with $u = 0.22$, $I$ reaches 0.10 after 7.2 days, while the model has the step to 0.08 only. The text
above and all numbers below use the intended reading.

Other differences:

- **First step.** The source shifts the threshold so that the event comes on a line in the expected
  direction. ddma ends the first step on either of the two lines.
- **Time.** ddma also computes an interval for the length of every step, so it can bound the time to
  the target (R-0276, with `reissig2019symbolic`, Thm. V.6). The source proves "after finitely many
  steps" only.
- **Which cells count as inside.** The source takes fewer (`safe_states`, `target_states` choose).

## Reproduction

`reproductions/arxiv2023_ding.py` (quick tier, about 20 s).

| | Source | ddma |
|---|---|---|
| starts of Figs. 4 and 5 that reach the target | 5 of 5 | 5 of 5 |
| event times of the run in Figs. 6 and 7 (days), same choices | 37, 50, 72, 89, 106, 124, 140, 159, 175, 194 (read off) | 37, 50, 73, 89, 106, 124, 140, 159, 175, 194 |
| cells on lines from which the state can stay in the target | not printed | 138 of 142; 142 with the sharper function |
| cells on lines from which the target is reached | not printed | 432 of 432 |
| closed loops with the rule (37) to (40), 200 days | figures | from all five starts in the target for good after 23 to 74 days |
| proven time to the target, fastest choice | none | at most 10 to 32 days |

Not reproduced, or different:

- With the source's function and its interior sets, 6 of the 11 choices of the run in Fig. 7 are allowed. With the
  sharper function and all cells that lie inside, 10 of 11 are, and all 11 lead to won cells only. The
  run touches $I = 0.05$, which the source's own interior set leaves out.
- **Optimal control (42).** As printed, (42) asks for the target at day 200 only. Its best input
  costs 341. The source's curve settles near $u = 0.24$ and costs about 345 (read off), so more was
  probably asked than is printed.
- The set of starts $X_0$ and the way the infinite sum in (37) is minimised are not printed. The
  caption of Fig. 6 says $x_0 = (0.80, 0.07)$, the text and the figure $(0.80, 0.085)$.

## In the comparison

`ddma.event_steps.reach` takes the idea to other systems: the controller picks an input and a
threshold (1, 2 or 4 cell widths) and acts again when *some* coordinate has changed by it. It uses
the shared grid of boxes and growth bounds, and looks once per base period, as the comparison runs
every method. On the epidemic, one look per day, 55 x 50 cells:

| Method | Won share of the state set | Starts won | Proven worst time from the starts |
|---|---|---|---|
| `ddma.symbolic.flow_bound`, a new decision every day | 36.8 % | 0 of 5 | none |
| `ddma.event_steps.reach`, a decision when the state has changed | 95.4 % | 5 of 5 | 65 days |
| `ddma.durations.reach`, the controller chooses 1, 2 or 4 days | 97.2 % | 5 of 5 | 33 days |

Deciding every day fails on this grid because $S$ moves less than a cell per day, so the model
cannot exclude that it stands still. On a grid with twice as many cells per axis it wins 94.1 % and
all five starts. Waiting for a change repairs that on the coarse grid. Choosing the waiting time does a
little better here, probably because all runs then end at the same time, while an event comes at
different times for different states of a cell, which makes the set of possible ends larger.
