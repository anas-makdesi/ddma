# Controllers for systems learned with deep kernels (Reed, Laurenti and Lahijanian 2023)

**Source:** `reed2023promises` (Reed, Laurenti and Lahijanian, "Promises of deep kernel learning for
control synthesis", IEEE Control Systems Letters 7, 2023), read in arXiv 2309.06569 (versions 1 and 2) on
2026-12-23, together with the authors' program. Theory register: [R-0133](../theory/R-0133.md).
**Code:** {mod}`ddma.methods.deep_kernel` ({func}`~ddma.methods.deep_kernel.fit_deep_kernel`,
{func}`~ddma.methods.deep_kernel.fixed_error_system`,
{func}`~ddma.methods.deep_kernel.redrawn_error_system`), {mod}`ddma.methods.sparse_traces`,
{class}`ddma.numerics.gaussian_process.GaussianProcess`; reproduction
`reproductions/lcss2023_reed.py`; tests `tests/test_deep_kernel.py`, `tests/test_sparse_traces.py`.

Wave 9 of the abstraction-methods plan, roadmap M4.20.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: planned (once the rule for comparing methods whose answer is a probability is
  decided, comparison phase).

## What it answers

The system is $x^+ = f_a(x) + v$ with Gaussian noise $v$. The functions $f_a$ are unknown, and there are
transitions from experiments. Which controller makes the probability large that the state visits some regions and avoids
others, and how large is it?

$f_a$ is learned with a Gaussian process, which gives a mean $\mu_a(x)$ and a standard deviation $\sigma_a(x)$ at
every state. With a *deep kernel*, a network $g_a$ first maps the state to features, and two states
count as close when their features are close. The network is trained with many transitions, and the process then uses few.

```python
import numpy as np
import ddma
from ddma import core
from ddma.methods.deep_kernel import fit_deep_kernel, fixed_error_system
from ddma.methods.sparse_traces import sparse_trace_bounds

X, rng = core.Box([-1, -1], [1, 1]), np.random.default_rng(0)
std, models = np.array([0.05, 0.05]), []
for push in (0.3, -0.3):  # two inputs: push right, push left
    x = rng.uniform(-1, 1, (60, 2))
    y = np.stack([x[:, 0] + push, 0.5 * np.sin(x[:, 1])], axis=1) + std * rng.normal(size=(60, 2))
    models.append(fit_deep_kernel(x, y, noise=std))  # features=network for a deep kernel

cells = ddma.RectangularPartition.uniform(X.lo, X.hi, [16, 16])
system = fixed_error_system(
    models, X, core.GaussianNoise(0.0, std=std), cover=cells, delta=0.01, pieces=2
)
sets = {"o": [core.Box([-0.25, 0.5], [0.25, 1])], "d": [core.Box([0.5, -1], [1, 1])]}
r = sparse_trace_bounds(system, cells, "G !o & F d", sets, rounds=1)
r.lower[r.index_of(np.array([[-0.5, 0.0]]))]  # the controller found reaches this
```

`r.lower` holds for the unknown real system with confidence 0.99, *if* the coordinates of the $f_a$ are independent draws from the Gaussian processes that were fitted
(the next section). {func}`~ddma.methods.deep_kernel.model_assumption` records this condition.

## Two readings of the learning error

The true function is drawn once. Its distance to $\mu_a$ is unknown, but it does not change during a run.

| | {func}`~ddma.methods.deep_kernel.redrawn_error_system` (the source) | {func}`~ddma.methods.deep_kernel.fixed_error_system` |
|---|---|---|
| next state | $N(\mu_a(x), \sigma_a^2(x) + V)$, a new error in every step | $\mu_a(x) + e_a(x) \odot w + v$, with $w \in [-1, 1]^n$ chosen by an adversary |
| $e_a$ | | bound on the error on the whole state space at once |
| guarantee for the real system | for one step; Theorem 2 of the source claims it for whole runs, which is false (R-0133, item 3) | for runs of any length, with confidence $1 - \delta$ (R-0133, item 5) |

*Example.* The learned function is an unknown constant with standard deviation 1. Goal: reach $[1, 2]$, avoid the two
strips next to it. If the error were redrawn, every step would be a new attempt and the goal would be met with probability 0.88. In truth the state goes to
the constant and stays there, and the probability is 0.14.

**The guarantee stands on the model.** Both columns assume that the kernel describes the unknown function. For the deep kernels
of the source's own examples it does not (see below), and the data at hand do not show it.

## What differs from the source

| Source | ddma |
|---|---|
| ranges of the mean and the deviation on a cell from one quadratic and three linear programs (after Patanè et al. 2022) | a formula with the slope at the centre of a box of features (R-0133, item 2); smaller boxes with `pieces`, `cuts` |
| largest landing probability at one of the two extreme variances | the correct largest value ([R-0090](../theory/R-0090.md)); the printed one can be too small (R-0133, item 1) |
| linear bounds of the network from auto_LiRPA (authors' program) | CROWN bounds, as for {doc}`mathiesen2025certified` |
| short training of the kernel with Adam (authors' program) | the likelihood is maximised (L-BFGS) |
| moves of the abstraction with small probability | left out soundly, through two extra states (R-0133, item 6) |
| cells are halved along the axis that makes the volume of the box of features smallest | the same ({func}`~ddma.methods.deep_kernel.split_axis`) |
| score of a cell (Sec. V) | the same; `score="lowest"` is what the authors' program does |

## Reproduction

The networks and data are our own (sizes of Table I; the trained networks are stored in `reproductions/data/lcss2023_reed_networks.npz`, because training ends at slightly different networks on different processors), and the dynamics and the settings of the training are those of the authors' program. Run times are not compared.

**Accuracy (Table II).** Largest error of the mean / largest standard deviation, first input, 100,000 points. "Short training" uses the training settings of the authors' program, "maximised" the maximum of the likelihood on the same data.

| | 2 states: printed | short | maximised | 3 states: printed | short | maximised | 5 states: printed | short | maximised |
|---|---|---|---|---|---|---|---|---|---|
| plain process | 0.678 / 0.347 | 0.92 / 0.51 | **0.053** / 0.042 | 1.852 / 0.526 | 1.09 / 0.36 | **0.011** / 0.008 | 0.748 / 0.782 | 0.63 / 0.80 | **0.073** / 0.038 |
| network + process on its error | 0.059 / 0.322 | 0.04 / 0.46 | 0.041 / 0.000 | 0.116 / 0.521 | 0.09 / 0.32 | 0.073 / 0.001 | 0.286 / 0.780 | 0.25 / 0.80 | 0.101 / 0.001 |
| deep kernel, all features | 0.258 / 0.182 | 0.46 / 0.27 | 0.051 / 0.008 | 0.214 / 0.164 | 0.64 / 0.16 | 0.072 / 0.005 | 0.191 / 0.263 | 0.29 / 0.28 | 0.105 / 0.026 |
| deep kernel, own feature | 0.172 / 0.128 | 0.21 / 0.10 | 0.052 / 0.007 | 0.086 / 0.154 | 0.11 / 0.05 | 0.072 / 0.004 | 0.129 / 0.178 | 0.11 / 0.05 | 0.108 / 0.016 |

- With short training the main points of the source come out: the plain process is worst in every dimension, and the deep kernel on its own feature is the better of the two deep kernels. The network with a process on its error changes places with one of them in 3 and in 5 states.
- **The advantage over the plain process disappears when the likelihood is maximised.** After the short training the length scale and the noise level are still near their starting values (noise
  about 0.1 instead of 0.01). Trained to the end, on the same 100 to 400 transitions, the plain process beats or matches every model of the source's table, without a network and
  without the 900 to 49,750 transitions that train one.
- Trained to the end, the deep kernels are overconfident: 43 to 85 % of the values lie within two standard deviations, where 95 % are expected. The source reports this effect for one of its models (21 %).

**The planar example** (goal $\varphi_2$: avoid $b$, visit $a$ and $c$). Percent of the volume where the goal is met with probability at least 0.95 (yes), or less than 0.95 (no):

| | states | yes | no | undecided | after two refinements: yes | no | undecided |
|---|---|---|---|---|---|---|---|
| printed, all features | 861 | 53.2 | 20.0 | 26.8 | 73.5 | 26.5 | 0.1 |
| all features, short training, rule of the source | 861 | 55.2 | 18.6 | 26.3 | 64.9 | 20.6 | 14.5 |
| plain process, maximised, rule of the source | 861 | 71.9 | 17.6 | 10.5 | 75.0 | 19.0 | 6.0 |
| **plain process, maximised, corrected, confidence 0.99** | 861 | 59.3 | 17.0 | 23.7 | 65.4 | 17.4 | 17.2 |

The first abstraction agrees with the printed one. After two refinements ddma leaves 14.5 % undecided where the source has 0.07 %. The corrected rule with a well-trained plain process guarantees more than the source's method did with a deep kernel
before refinement.

**The car** (Table III, three states, goal $\varphi_1$: avoid $b$, reach $a$), and the **five-state example** (same goal), before and after two refinements:

| | states | yes | no | undecided | after: states | yes | no | undecided |
|---|---|---|---|---|---|---|---|---|
| car, printed, plain process | 20,482 | 17.7 | 40.9 | 41.5 | 40,482 | 36.7 | 43.4 | 19.9 |
| car, printed, all features | 20,482 | 18.6 | 36.3 | 45.1 | 40,490 | 38.1 | 39.0 | 22.9 |
| car, printed, own feature | 20,482 | 20.1 | 36.5 | 43.5 | 38,885 | 42.7 | 44.1 | 13.3 |
| car, own feature, short training, rule of the source | 20,482 | 24.1 | 34.5 | 41.5 | 40,482 | 39.2 | 36.3 | 24.5 |
| the same, lowest scores refined first | 20,482 | 24.1 | 34.5 | 41.5 | 40,482 | 41.9 | 36.1 | 22.0 |
| car, all features, short training, rule of the source | 20,482 | 18.2 | 32.1 | 49.7 | 40,482 | 18.3 | 33.2 | 48.6 |
| the same, lowest scores refined first | 20,482 | 18.2 | 32.1 | 49.7 | 40,482 | 21.3 | 34.6 | 44.1 |
| car, plain process, short training, rule of the source | 20,482 | 12.9 | 28.8 | 58.2 | | | | |
| car, plain process, maximised, rule of the source | 20,482 | 30.8 | 34.6 | 34.6 | 39,336 | 42.2 | 37.2 | 20.6 |
| the same, lowest scores refined first | 20,482 | 30.8 | 34.6 | 34.6 | 39,336 | 43.7 | 37.8 | 18.5 |
| **car, plain process, maximised, corrected, confidence 0.99** | 20,482 | 23.7 | 34.0 | 42.4 | 40,482 | 29.7 | 35.0 | 35.3 |
| five states, printed, own feature | 21,171 | 17.1 | 15.9 | 67.0 | 42,633 | 44.4 | 16.2 | 39.5 |
| five states, own feature, short training, rule of the source | 21,171 | 11.3 | 14.1 | 74.6 | 41,171 | 11.3 | 14.1 | 74.6 |
| the same, lowest scores refined first | 21,171 | 11.3 | 14.1 | 74.6 | 41,171 | 14.8 | 14.6 | 70.6 |
| **five states, plain process, maximised, corrected, confidence 0.99** | 21,171 | 16.8 | 14.1 | 69.1 | 41,171 | 16.8 | 14.1 | 69.1 |

- The first abstractions of the car agree with the printed ones: 18 to 24 % yes for the deep kernels, against 19 to 20 %, and 13 % against 18 % for the plain process with short training. Its refinement needs more than 15 GB of memory and was not run. For the five states ddma guarantees 11.3 % where the source has 17.1 %.
- The order of refinement matters when more than 10,000 cells are open. With the order in the text of the source (highest score first) the car with all features and the five states gain almost nothing. With that of the authors' program (lowest first) the car with the own feature
  reaches 41.9 % yes, close to the printed 42.7 %. The gains of the car with all features (38.1 %) and of the five states (44.4 %) were not reached. The networks of the source are not published, so the reason could not be traced. In the planar example the order
  makes no difference, because every open cell is refined.
- The corrected rule guarantees 24 % of the volume for the car before and 30 % after refinement, where the false rule says 31 % and 42 % for the same model.
- For the five states the source shows no plain process, since it "cannot scale". Trained to the end it runs here (75 min for three rounds), and with the corrected rule it guarantees as much before refinement as the source reports for a deep kernel (16.8 % against 17.1 %).

**Runs of the true system.** From 200 states of the yes part, 20 runs each: all met the goal, also with the uncorrected rule. Its error does no harm in these examples, because a run seldom visits the same place twice.

**Fig. 1** (a planar field, 100 transitions, noise of variance 0.01): at the 25 points of the picture the largest radius of the 95 % circle is 0.72 for the plain process and 0.19 for the deep kernel after
short training, 0.52 and 0.08 with the likelihood maximised. Here the deep kernel is better (largest error 0.19 against 0.47): the field varies quickly and the 100 points leave gaps.

## Known issues

- **Theorem 1**, upper bound: false when the interval of the variance contains the most dangerous value in its inside (R-0133, item 1).
- **Theorem 2**: false for runs of more than one step (R-0133, item 3).
- **Data used twice.** The network is trained on data that contain the transitions of the regression, and length scale and signal are fitted on them. The posterior is then not the law of the function given the data. For a
  guarantee, train and fit on separate transitions (`hyper_data`).
- **The model may be wrong.** With confidence 0.99 the error bound should hold everywhere. For the plain process it did at all of 50,000 points, in 2, 3 and 5 dimensions. For the deep kernels up to
  20 % of the points were outside in the planar example and up to 68 % for the car (in one coordinate), and up to 2 % for the five states.
- **The authors' program** computes the reported deviation as a sum of standard deviations, where the paper defines the square root of the summed variances, and it refines the cells with the lowest scores first.

## Not reproduced

- The authors' networks and random data, so all numbers differ in the digits.
- The variants of Table II whose networks are trained on the few transitions only (rows "L").
- Run times; Figs. 3 and 4 as drawn; the 1,000 simulated runs from the marked states (ddma simulates from states of its own yes part).
