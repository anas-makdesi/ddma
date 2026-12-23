# Neural simulation relations between two given systems (Nadali et al. 2024)

**Source:** `nadali2024transfer` (Nadali, Zhong, Trivedi and Zamani, "Transfer Learning for Control Systems
via Neural Simulation Relations", arXiv:2412.01783v1), read in full on 2026-12-23; a preprint, no published
version found. The authors' code is announced as supplementary material and was not found. Proof by
integer programs: `tjeng2019evaluating`; training step: `kingma2015adam`; relation:
`tabuada2009verification`, Def. 9.6. Theory register: [R-0114](../theory/R-0114.md).
**Code:** {mod}`ddma.methods.neural_simulation`, {mod}`ddma.methods.network_training`; reproduction
`reproductions/arxiv2024_nadali.py`; tests `tests/test_neural_simulation.py`,
`tests/test_network_training.py`.

Catalogue entry #137 (wave 8).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because the method relates two given systems and leaves the controller
  open, while every benchmark of the comparison holds one system and a goal.

## System class

Two discrete-time systems without disturbance: the *source* $\hat x^+ = \hat f(\hat x, \hat u)$, for which
a controller exists, and the *target* $x^+ = f(x, u)$, on which it is to run. State and input sets are boxes.
ddma asks for linear outputs $y = H x$, $\hat y = \hat H \hat x$ (the source: Lipschitz outputs). Both
systems may be black boxes with known Lipschitz constants, or known equations.

In ddma's words the source is the abstract system and the target the concrete one.

## Method

1. **Two networks:** $V(x, \hat x)$ says which states are related, $u = K(x, \hat x, \hat u)$ answers the source's
   input. $R$ holds the pairs with $V \ge \frac12$ and outputs within $\varepsilon$
   ({class}`~ddma.methods.neural_simulation.NeuralRelation`).
2. **Train** them on samples of both systems ({func}`~ddma.methods.neural_simulation.fit_relation`).
3. **Prove** that a step never leaves $R$: from samples and Lipschitz constants
   ({func}`~ddma.methods.neural_simulation.check_on_samples`), or from the equations by integer
   programs ({func}`~ddma.methods.neural_simulation.certify_relation`).
4. **Repeat** with the counterexamples until the proof succeeds
   ({func}`~ddma.methods.neural_simulation.learn_relation`), then run any controller of the source on the
   target ({func}`~ddma.methods.neural_simulation.transfer`).

## Guarantee

From related starts, whatever drives the source: as long as the source stays in $\hat X$, the target stays in
$X$ and the outputs differ by at most $\varepsilon$ at every step. An $\varepsilon$-approximate alternating
simulation relation with an interface, so results for the source's outputs hold for the target up to
$\varepsilon$.

**Example.** $x^+ = x + u$, $\hat x^+ = 0.9 \hat x + 0.2 \hat u$. The interface $u = \hat x^+ - x + 0.5 (x - \hat x)$ halves
the error at every step, so every pair with $|x - \hat x| \le 0.2$ stays that close.

## Complexity

The proof from samples needs about $e^{-(n + \hat n)} \hat e^{-\hat m}$ evaluations and small Lipschitz
constants; it is practical for two or three states in total. The integer programs have one binary
variable per neuron of undecided sign (up to 40 here) and one program per condition and box; the pendulum
(six states, one input) takes about 20 boxes and a few seconds. Exponential in the number of neurons in the worst
case.

## Reproduction (`reproductions/arxiv2024_nadali.py`)

**Double pendulum** (Sec. 5.2; target: four states, two inputs; source: two states, one input):

| | source | ddma |
|---|---|---|
| $\varepsilon = 0.05$ | networks 5 x 20 and 5 x 200, 12 h of training on a GPU | 12 and 16 neurons, about 1.5 min on a CPU, **proven** |
| $\varepsilon = 0.01$ | not tried | **proven** |
| largest output error in runs (Fig. 4) | below 0.05 | 0.046 in 100 runs of 500 steps (0.008 for $\varepsilon = 0.01$) |

Training enlarges the proven relation for $\varepsilon = 0.05$ from 9.5 % to 28 % of the pairs with outputs within
$\varepsilon$. For $\varepsilon = 0.01$ no larger relation than the start of the training (below) was proven.
The set of the source is $[-0.5 + \varepsilon, 0.5 - \varepsilon]^2$, not $[-0.5, 0.5]^2$, so that the target has room.
The source's controller is ddma's own.

**Vehicle** (Sec. 5.1; $\varepsilon = 0.02$): **not reproduced.** When the source drives straight and then turns left
or right, the target must first turn its steering wheel, at a limited rate. The best target start and inputs
found by optimisation with known equations give an output error of 0.09, more than four times the
printed $\varepsilon$, for any interface. This is numerical evidence (a local search), not a proof. A single gentle run as in Fig. 2 can
of course stay closer.

Not reproduced (`docs/REPRODUCTION.md`): the vehicle's relation and Fig. 2, the authors' networks and
Lipschitz constants, their controllers, all times.

## Known issues in the source

- **Thm. 10 is false as printed.** (10) asks for a start pair with a large $V$, not that its outputs are within
  $\varepsilon$, but the proof uses that. A scalar example meets all of (10) to (16) with an empty relation
  (R-0114, item 2).
- **With start pairs from the data set the conditions cannot be met.** (13) asks that $V$ grows by $\eta$ at
  every step. Where $V$ is already largest it cannot. Precisely, the conditions then force $\mathcal L_V e/2 =
  \eta$; the printed values are 0.023 against 0.3 and 0.09975 against 0.1. Asking only for a margin after the
  step repairs the theorem (R-0114, item 3), with (15) at $\eta$ in place of $2 \eta$: then the printed
  numbers suffice for the vehicle and just fail for the pendulum (0.1115 against 0.1).
- **The printed $\mathcal L_K$ rules out the printed $\varepsilon$.** An interface that changes so little with
  $\hat u$ cannot follow two different source inputs. If all inputs count, as in Def. 5, the error is at least
  0.075 for the pendulum (printed 0.05) and at least 0.029 for the vehicle (printed 0.02); R-0114, item 6.
- **Inputs that always leave.** Def. 5 asks for a related next pair for every $\hat u \in \hat U$, and Def. 1 for
  $\hat f$ to map into $\hat X$. In both case studies some inputs drive the source out of $\hat X$ (the car always
  moves forward), so no relation exists for any $\varepsilon$. ddma only counts inputs that keep the source inside.
- **Too few samples.** A grid with the printed $e$ and $\hat e$ over the pairs with outputs within $\varepsilon$ has $4
  \cdot 10^{21}$ pairs times 2000 inputs for the vehicle and $10^9$ times 4000 for the pendulum; printed
  are $5 \cdot 10^7$ and $1.5 \cdot 10^6$.
- **Lipschitz constant of the vehicle:** 1.1 is printed; in the infinity norm it is 1.498 (heading,
  $1 + 0.1 \tan 1 + 0.1 / \cos^2 1$).
- **Loss of $K$:** it compares the outputs one step ahead. The car's inputs reach its position after two steps
  (speed) and three steps (steering), so this loss does not see them.
- **Fig. 2** shows 1000 steps of the car, but the printed model leaves $\hat X$ within 149.
- **Norms:** the constants are used in the infinity norm, while the cited bound by spectral norms is for the
  Euclidean norm.
- (15) moves $K$ by $e/2$ although its input $\hat u$ moves by $\hat e/2$ too; no effect with the printed values
  ($\hat e < e$). The text calls $u_1$ acceleration and $u_2$ steering, the equations have it the other way
  round.

## Deviations from the source

- **Proof:** integer programs on known equations in the reproduction; the source uses samples only, as
  {func}`~ddma.methods.neural_simulation.check_on_samples` does (not feasible for six states).
- **Training:** other losses (R-0114), and a start that already is a relation for the linearised pair: $K$ a linear
  feedback, $V$ a box with cut corners. From random weights, every training run that was tried
  ended with rare violations of the step condition, which the proof found.
- **Outputs** must be linear, disturbances are refused. $V$ is not squeezed into $[0, 1]$.
- $K$ is clipped to $U$; the source does not say how it keeps inputs admissible.

## Related later work

Papers that cite the source were checked by abstract on 2026-12-23 (nine in OpenAlex); none corrects it. The
random version by the same group is Nadali et al. 2025 (catalogue #146).
