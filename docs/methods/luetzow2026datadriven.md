# Conformant identification (Lützow, Kochenderfer and Althoff 2026)

**Sources:** `luetzow2026datadriven` (read in full as arXiv:2611.31127v1, a preprint of November 2026):
Defs. 9 to 12, Prop. 1, Thms. 1 to 4, Sec. VI. `luetzow2026reachset` (IEEE Trans. Autom. Control 71(5), 2026,
read as arXiv:2407.11692v3; the printed version was compared): Algs. 1 and 3, Thm. 2, Lemmas 1 to 4, Sec. VII-B.
Theory register [R-0153](../theory/R-0153.md).
**Code:** {mod}`ddma.methods.conformant_identification`
({func}`~ddma.methods.conformant_identification.identify`,
{class}`~ddma.methods.conformant_identification.ConformantModel`,
{func}`~ddma.methods.conformant_identification.identify_step`); reproductions
`reproductions/arxiv2026_luetzow.py`, `reproductions/tac2026_luetzow.py`; tests
`tests/test_conformant_identification.py`.

Catalogue entry #229 of the [abstraction-methods plan](https://claude.ai/artifact/1pe6XfVMirekhkQQ3acG2s),
wave 11.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.conformance.lti.safety`).

## Problem

A model of a system is given, for example from physics, and recorded runs of the real system. No recorded run is reproduced
exactly: there are disturbances, measurement noise, and the model is a little wrong. How large must the uncertainties of the model be so that it explains all
runs, and can we trust it on the next run?

## Assumptions

- A nominal model $x^+ = f(x, u)$, $y = g(x, u)$ with derivatives, or an input-output model (ARX, NARX). Disturbances and noise
  are inputs, so the user says where they act.
- Templates $G_x$, $G_u$: the shapes of the uncertainty sets. Only their sizes are identified, and the centres for linear models.
- For the statement about new runs: the runs are independent draws from one law, and the model was chosen without them.

## Method

Along the nominal run of every record the model is linearised. The recorded deviations must then lie in zonotopes whose sizes are linear in the unknown scales $s$ (source:
$\alpha$), and so is the sum of the edges of the reachable output boxes. One linear program gives the smallest sets with
which the model conforms to the data, in one of three senses:

| `relation` | every recorded run | what it is good for |
|---|---|---|
| `"reachset"` | each output is in the reachable set of its time | statements about single times (stay in a set, reach a set) |
| `"trace"` | the whole output sequence is one run of the model | statements about output sequences |
| `"simulation"` | states and outputs are one run of the model | statements about state sequences; needs measured states |

Each relation implies the ones above it. For a nonlinear model the linearisation error is paid by an additive model error that is
computed afterwards ({func}`~ddma.methods.conformant_identification.error_bounds`).

If the model has unknown parameters, {func}`~ddma.methods.conformant_identification.fit_parameters` looks for those with the smallest
sum of largest prediction errors first (local search, no guarantee needed).

## Guarantee

Published (R-0153, item 5): with $M$ recorded runs and $d$ identified numbers, the model conforms to a new run with probability at least
$1 - \zeta$, with confidence $1 - \beta$. Example: $d = 5$ and 500 runs give 95 % with confidence $1 - 2 \cdot 10^{-7}$.
{meth}`~ddma.methods.conformant_identification.ConformantModel.guarantee` returns it with its assumptions. ddma refuses it if the cost was computed from the recorded runs of a
nonlinear model.

It is a statement about **one new run from the same law**, not about every run, and not about runs under a controller that was designed
with the model.

## Use

```python
import numpy as np
from ddma.methods.conformant_identification import LinearModel, Runs, identify

# x1+ = x1 + 0.1 x2, x2+ = x2 + 0.1 (u + w), y = x1 + v; the inputs are (u + w, v)
model = LinearModel([[1, 0.1], [0, 1]], [[0, 0], [0.1, 0]], [[1, 0]], [[0, 1]])
rng = np.random.default_rng(0)
x0, u = rng.uniform(-1, 1, (200, 2)), np.zeros((200, 10, 2))
u[:, :, 0] = rng.uniform(-1, 1, (200, 10))
real = u + rng.uniform(-1, 1, u.shape) * [0.2, 0.01]  # what the system really receives
x, y = x0, []
for k in range(10):
    y.append(model.output(x, real[:, k]))
    x = model.step(x, real[:, k])
found = identify(model, Runs(u, np.stack(y, 1), x0), "trace")
print(found.scales_u, found.violation(beta=0.01))
```

**One step of an unknown linear system.** {func}`~ddma.methods.conformant_identification.identify_step` finds the linear model and
the disturbance box together (R-0153, item 7), and the result is a successor oracle for the grid abstraction. No noise bound has to be known. In exchange the abstraction rests on an
assumption that is right only up to a probability per transition. In the comparison it gives the DC motor of Pola and Tabuada
98 % of the state set, the same as with the known model, from 600 transitions.

## Complexity

One or two outputs per condition: one linear program with $d$ unknowns, whatever the number of runs (facets; rows are added when violated).
Otherwise one unknown per zonotope factor and data point (`luetzow2026reachset`, Lemma 4). ddma chooses.

## Differences from the sources

- The costs get a small fixed addition, also where they are 0. The preprint perturbs the cost by a relative
  $10^{-4}$. Applied entry by entry, this leaves a scale with cost 0 without a price, and the solution is not unique, which the theorem needs. Example:
  the rate of a pendulum observed for one step only.
- The TAC paper adds up the cost over the recorded runs. For nonlinear models the cost then depends on them, and the later theorem does
  not apply; ddma asks for separate nominal runs (`cost_runs`), as the preprint does.
- Membership of planar zonotopes uses the normals of all generators and the axes, also when all generators are parallel.
- The second-order remainder uses given bounds on the second derivatives.

## Known issues

- **Misprint in the TAC paper** (MINOR; preprint and printed version). The ARX form of the pedestrian model is printed with $p_2 = -2$, $p_4 = -1$. The
  two are swapped: with $p_2 = -1$, $p_4 = -2$ it reproduces the state-space model to $10^{-14}$. As printed it is
  unstable (poles of size 1.41). The figure of the paper grows like the right model.
- Conformance is a statement about recorded runs. A model with sets that are too small in one direction stays unnoticed if no recorded run goes there.
- Give the outputs comparable units. The cost adds up their widths, so an output in much smaller units hardly counts; below a share of $10^{-4}$ ddma cannot make sure that the solution
  is unique and says so in the guarantee. A template entry that is only a rounding error (`cos(pi / 2)`) counts as a real, very cheap
  effect: write 0.
- `"reachset"` conformance does not cover sequences: in the pendulum example the reachset model reproduces none of the new traces.

## Reproduction

`reproductions/arxiv2026_luetzow.py` (numbers in brackets: the paper).

| result | paper | ddma |
|---|---|---|
| Example 6: chance that 500 runs give a coverage below 0.95 | less than $10^{-6}$ | $1.7 \cdot 10^{-7}$ |
| Example 6: runs for a coverage of 0.98, confidence $1 - 10^{-6}$ | about 1160 | 1162 |
| Fig. 3 (pendulum, 200 draws, 50 to 200 runs): draws below the bound with confidence 0.99 | 5 of 2400 | 13 of 2400 (24 are allowed) |
| Fig. 3: number of runs that fix the solution | 2.2 to 2.7; simulation 2.8 to 2.9 | 2.4 to 3.5; simulation 2.9 to 3.0 |
| Fig. 4 (quadrotor), sets without the linearisation error: new runs covered, small to large uncertainty | 0.90 to 0.70 | 0.87 to 0.67 |
| Fig. 4, sets with the linearisation error: new runs covered; size ratio | 0.96; 1.07 to 1.30 | 0.91 to 0.93; 1.05 to 1.22 |

Table III, 200 runs, 50 draws: share of 100 new runs covered in the sense that was asked for, and size of the sets relative to the reachset row.

| | pendulum | | quadrotor | |
|---|---|---|---|---|
| | ddma | paper | ddma | paper |
| reachset | 0.99, 1.00 | 0.99, 1.00 | 0.97, 1.00 | 0.97, 1.00 |
| trace | 0.98, 1.00 | 0.98, 1.00 | 0.97, 1.01 | 0.97, 1.01 |
| simulation | 0.98, 1.31 | 0.99, 1.30 | 0.95, 1.58 | 0.98, 1.67 |
| box of the residuals, trace | 0.97, 1.60 | 0.98, 1.61 | 0.93, 1.36 | 0.91, 1.30 |
| box of the residuals, simulation | 0.99, 1.33 | 0.99, 1.31 | 0.96, 1.81 | 0.97, 1.75 |

In Fig. 3 the mean coverage stays above the bound for the mean in all cases but one (simulation, 50 runs: 0.940 against 0.941, within the
scatter of 200 draws). The robot arm of Table III is not here.

`reproductions/tac2026_luetzow.py`, Table II, cost relative to the true model with the true sets.

Median (mean) over 100 test suites per system; the paper prints the mean over the systems.

| system | true model, new sets | measurement errors only | parameters first, largest errors | parameters first, squared errors |
|---|---|---|---|---|
| paper, mean | 1.00 | 1.88 | 1.02 | 1.16 |
| pedestrian | 1.00 (1.00) | 1.05 (1.06) | 1.02 (1.02) | 1.03 (1.03) |
| pedestrian, ARX form | 1.00 (1.00) | 1.54 (1.53) | 1.03 (8.14) | 1.04 (7.77) |
| Lorenz | 1.00 (1.00) | 1.35 (1.36) | 1.02 (1.03) | 1.04 (1.04) |
| NARX1 | 1.26 (2.69) | 2.94 (3.99) | 1.25 (2.70) | 1.24 (3.02) |

Two numbers do not fit the paper. For the ARX form the parameter search, started near 0 as in the paper, ends in a wrong local minimum in
some suites (3 of the first 14; costs 20 to 50 times too large); started at the true parameters it finds them.
Which suites end there depends on the processor: the mean 7.77 is 8.14 on some. For NARX1 even the true model needs
sets of a larger cost than the true ones, in a few suites much larger. The paper prints neither its inputs nor how it draws the deviations, which may be the reason
(a guess). The ARX form itself is printed with $p_2$ and $p_4$ swapped: as printed it is off by 42 from the state-space
form, with $p_2 = -1$, $p_4 = -2$ by $6 \cdot 10^{-15}$.

## Not covered

- The black-box part of the TAC paper (genetic programming) and its simultaneous gray-box search.
- `liu2023guaranteeing`: identification together with a controller, for robots; its Cor. 1 is a condition on single steps
  (of simulation type, with estimated states) that gives reachset conformance for all times.
- Recursive and compositional identification, hybrid systems, and the closed form of the error sets with several steps in the preprint's appendix.
- `roehm2019model`, the survey on conformance (2019), could not be opened.

## Open

- A bound on the coverage after the fact, from the number of runs that decide the solution (Remark 4 of the preprint). ddma has the theorem of
  `campi2018general` for that.
- Statements about runs under a controller designed with the model.
- MATLAB parity.
