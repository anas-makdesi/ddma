# Neural networks as certificate functions (Wooding et al. 2026, Fossil 2.0)

**Source:** `wooding2026kinductive` (NeuS 2026, read as arXiv:2605.20108v1), Lemma 2, Prop. 6, Thm. 7, Sec. 6, App. C; `edwards2024fossil` (HSCC 2024, read as arXiv:2311.09793), Sec. 2.4, the loop of training and proof; `so2024train` (read as arXiv:2310.15478), Thm. 1, what to train for.
Theory register [R-0337](../theory/R-0337.md).
**Code:** {mod}`ddma.methods.neural_certificates`, the rule `"expressions"` of {func}`ddma.core.check_certificate`, {mod}`ddma.numerics.inequalities`; reproduction `reproductions/neus2026_wooding.py`; tests `tests/test_neural_certificates.py`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.neural_certificates.safety`: a linear feedback cut off at the input limits and one network with 16 tanh neurons, on entries with at most three states, box sets and dynamics written in NumPy). Proven on five entries: `acc2d_l4dc` 22 % of the safe set, `dc_motor_lavaei` 100 %, `jet_engine_lavaei` 82 %, `lotka_volterra_2d` 55 %, `lotka_volterra_2d_euler` 100 %. Nothing was proven for `polynomial_samari`, `thermal_two_zone`, `lorenz_tac` and `dc_motor_pola`.

## Problem

Ellipsoids and polynomials are not flexible enough for every safe set. A neural network can take almost any shape, and it can be trained on samples. But a network that is right at all samples can be wrong between them.

## Idea

1. *Train* a small network until the conditions hold at sampled states.
2. *Prove* them for every state. If a state is found where one fails, add it and some neighbours to the samples and train again.
3. The proof knows nothing of the training. The sources use the solvers Z3 and dReal. ddma encloses $V(f(x))$ on a box by an affine function of the state plus an interval, and cuts the box in two where this is not enough.

*Several steps at once.* Usually $V \le 0$ must hold again after every step. Wooding et al. let $V$ grow up to $(k - 1)\,\varepsilon$ if it is back after $k$ steps. For $x_1^+ = -0.8\,x_2$, $x_2^+ = 0.8\,x_1$ and $V = x_1^2 + 0.6\,x_2^2 - 1$ one step can lead from $V = -0.0015$ to $0.065$, but after two steps $V$ is below 0 again.

## Guarantee

- `find_barrier` with $k = 1$, `find_safe_set`: a {class}`~ddma.core.Certificate` as on the page {doc}`../guides/certificates`, for every state and for ever.
- $k > 1$: a {class}`~ddma.methods.neural_certificates.KInductiveCertificate`. No run from the first states enters the unsafe set.
- If runs may leave the state set (`leaves=True`), both statements end at the first step outside, and the guarantee says so.
- A search without result says nothing about the system.

## Use

```python
import numpy as np
from ddma.core import Box, DiscreteTimeSystem
from ddma.methods.neural_certificates import best_feedback, find_barrier, find_safe_set

none = Box(np.zeros(0), np.zeros(0))  # no input
turn = DiscreteTimeSystem(
    lambda x, u, w: np.stack([-0.8 * x[:, 1], 0.8 * x[:, 0]], axis=1), Box([-2, -2], [2, 2]), none
)
start, avoid = Box([-0.5, -0.5], [0.5, 0.5]), Box([1.5, -1], [2, 1])
found = find_barrier(turn, start, avoid, rng=np.random.default_rng(0))
found.safety(start=start, avoid=avoid)

two = find_barrier(turn, start, avoid, rng=np.random.default_rng(0), k=2)
two.level, two.safety()  # V may go up to 0.1 in between

pendulum = DiscreteTimeSystem(  # upright, with a motor
    lambda x, u, w: np.stack(
        [x[:, 0] + 0.1 * x[:, 1], x[:, 1] + 0.1 * (np.sin(x[:, 0]) + u[:, 0])], axis=1
    ),
    Box([-1, -1], [1, 1]),
    Box([-3], [3]),
)
rng = np.random.default_rng(0)
feedback = best_feedback(pendulum, rng)  # linear, cut off at the limits
kept = find_safe_set(pendulum, feedback, rng=rng)
kept.contains([0.5, 0.0])
```

The dynamics, the controller and $V$ are ordinary NumPy functions. If they use an operation that has no enclosure (`floor`, a table), the check says so. A network that was trained elsewhere is checked by {class}`~ddma.methods.neural_certificates.CertificateNetwork` and {func}`~ddma.core.check_certificate`.

## Reproduction

Three systems with two states on $[-2, 2]^2$, each known from one recorded run.

| system | $k$ | printed network: (9a), (9b), (9c) | printed network: (9d) | own network of the same shape, all four |
|---|---|---|---|---|
| with sine, cosine, exponential | 2 | proven | fails, growth up to 0.042 | proven |
| polynomial | 3 | proven | fails, growth up to 0.256 (0.161 while runs stay in the state set) | proven |
| pendulum | 2 | network not printed | not printed | proven |

**The model from one run** works as described: 7, 6 and 5 steps give the printed equations again, up to $10^{-6}$.

**Both printed networks fail the paper's last condition.** It says that $B$ is not larger after $k$ steps, at every state where $B \le 0$. For the first system start at $(0.5, -2)$, which is an allowed first state. The next states are $(0.384, -1.896)$ and $(0.276, -1.786)$, and $B$ goes from $-0.151$ to $-0.135$.

- Rounding is not the reason. The paper prints two decimals, "allowing for rounding". For *all* numbers that round to the printed ones the condition fails: at $(0.3, -2)$ $B$ grows by at least 0.021 (first system), at $(2, -1.1)$ by at least 0.123 (polynomial system).
- The proof needs less than the paper asks: only $B \le 0$ again after $k$ steps. With the paper's $k$ this fails too: from $(0.17, -1.99)$ the first $B$ goes from $-0.0007$ to $0.040$, and from $(0.73, -0.34)$ the second one from $-0.0001$ to $0.023$, with all steps inside the state set.
- The first function is still useful: with 14 steps instead of 2 (and $\varepsilon = 0.15/13$) the weaker condition is proven. For the second one we found no such number of steps.
- We don't know the reason. The networks in the paper's files may be right and the printed ones not.

**The method itself works.** Networks of the same shapes that satisfy all four conditions are found and proven in seconds.

**Ordinary functions exist too.** The paper shows for its own functions that they are not ordinary ones ($k = 1$), and says for the first system that only the conditions with $k$ steps gave a solution. With networks of the same shapes and the same conditions for $k = 1$, ddma finds and proves ordinary functions for all three systems. The paper also says that several steps need fewer rounds of training. We did not measure that.

**Every simulated run leaves the state set.** The paper assumes $f : X \to X$. In all three examples each of 10,000 simulated runs from the first states leaves $[-2, 2]^2$, at the latest after 35, 6 and 2 steps. So the certificates, the paper's and ours, say that a run is safe until then. None of the simulated runs was unsafe later.

Not reproduced: see `docs/REPRODUCTION.md`.

## Limits

- Few states: up to three were tried. The number of boxes grows quickly with the dimension.
- The training is not reliable. It depends on the random start. Try other seeds, or more steps at once. For the polynomial system `conditions="printed"` works far better than the default, because it gives the training a clearer target.
- Inequalities without room can't be proven, so $V(f^k(x)) \le V(x)$ (`conditions="printed"`) fails if the system can rest inside $V \le 0$. The default conditions have no such problem.
- `find_safe_set` keeps the given controller; it does not train one. A trained controller can be checked with {class}`~ddma.core.ExpressionFeedback`.
- `system_from_run` needs data without any error. With noise use {doc}`samari2024trajectory`.
- dReal could not be installed for a second opinion. The check was compared with random samples instead.
