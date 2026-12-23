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

`r.lower` holds for the unknown real system with confidence 0.99, *if* each coordinate of $f_a$ is a draw from the Gaussian process that was fitted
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
| range of the variance of the mean and deviation on a cell by branch and bound (Patanè et al. 2022) | a formula with the slope at the centre of a box of features (R-0133, item 2); smaller boxes with `pieces`, `cuts` |
| largest landing probability at one of the two extreme variances | the correct largest value ([R-0090](../theory/R-0090.md)); the printed one can be too small (R-0133, item 1) |
| linear bounds of the network from auto_LiRPA | CROWN bounds, as for {doc}`mathiesen2025certified` |
| short training of the kernel with Adam | the likelihood is maximised (L-BFGS) |
| moves of the abstraction with small probability | left out soundly, through two extra states (R-0133, item 6) |
| cells are cut along the axis that the linear bounds stretch most | the same ({func}`~ddma.methods.deep_kernel.split_axis`) |
| score of a cell (Sec. V) | the same; `score="lowest"` is what the authors' program does |

