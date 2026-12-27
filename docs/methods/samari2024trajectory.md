# Polynomial certificates and controllers, also from noisy data (Samari et al. 2024, Oumer et al. 2025)

**Source:** `samari2024trajectory` (arXiv:2409.10026), Def. 2.2, Thm. 3.5 and Sec. 4; `oumer2025datadriven` (arXiv:2504.01007v1), Defs. 3, 4, Lem. 1, 2 and Sec. V.
Theory register [R-0314](../theory/R-0314.md) (the check), [R-0315](../theory/R-0315.md) (data and barriers) and [R-0316](../theory/R-0316.md) (controllers).
**Code:** {mod}`ddma.methods.polynomial_certificates`; reproductions `reproductions/arxiv2024_samari.py` and `reproductions/arxiv2025_oumer.py`; tests `tests/test_polynomial_certificates.py` and `tests/test_sums_of_squares.py`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.polynomial_certificates.safety`: the largest ellipsoid with $u = K x$ from 100 noisy transitions, on polynomial entries with 0 inside the sets).

## Problem

The next state is a polynomial in the state and the input, for example $x_1^+ = x_1 + \tau(-x_2 - 1.5\,x_1^2 - 0.5\,x_1^3)$. Its coefficients are known, or only noisy measurements of it are. Prove that runs never enter a forbidden set, or find a controller for which this is true. No grid.

## Idea

1. *From data to one system with an error.* All coefficients that explain the data lie in a small set. So $x^+ = C\,h(x, u) + e$ with the monomials $h$ and an error $e$ whose bound depends on the state: small where the data were, larger elsewhere.
2. *A function that separates.* Look for a polynomial $B$ with $B \le 0$ on the first states, $B > 0$ on the forbidden ones and $B(x^+) \le \kappa B(x)$. Or look for $V = x^\top P x$ and a controller $u = K(x)\,x$ together.
3. *Prove it.* The search may be wrong, the proof may not: every inequality is written as a sum of squares and checked in fractions.

## Guarantee

The result is a {class}`~ddma.core.Certificate` as on the page {doc}`../guides/certificates`. For a model from data the guarantee names what it rests on: the real system has only the given monomials, and the noise stays in its box.

## Use

```python
import numpy as np
from ddma.core import Box
from ddma.methods.matrix_zonotope_nonlinear import MonomialBasis
from ddma.methods.polynomial_certificates import find_controller, model_from_data

rng = np.random.default_rng(0)  # x+ = 1.2 x + 0.1 x^3 + u + w, |w| <= 0.01, not known
x, u = rng.uniform(-2, 2, (60, 1)), rng.uniform(-3, 3, (60, 1))
y = 1.2 * x + 0.1 * x**3 + u + rng.uniform(-0.01, 0.01, (60, 1))

terms = MonomialBasis([[1, 0], [3, 0], [0, 1]], 1)  # x, x^3, u
model = model_from_data(x, 0.01, terms, Box([-2], [2]), Box([-3], [3]), inputs=u, successors=y)
found = find_controller(model, start=Box([-1], [1]), avoid=Box([1.5], [2]))
found.safety(start=Box([-1], [1]), avoid=Box([1.5], [2]))  # for ever, for every such system
```

`find_barrier(system, start, avoid, degree=4)` is for systems without a controller, or with a given one. A known system is `PolynomialSystem.of(lambda x, u, w: [...], X, U, W)`.

## Reproduction

**What is printed does not hold, in all four examples.** Rounding is not the reason in any of them, but there are two kinds of failure:

- *The printed function is wrong, another one exists* (Samari et al.): the function $B$ with the printed controller breaks the condition. ddma finds a controller and a function for the same sets.
- *No such function can exist* (Oumer et al.): the claim itself is false as defined. That says nothing against the systems: with a factor (below) ddma proves both safe.

| example | what is printed | what ddma finds |
|---|---|---|
| jet engine (Samari et al.) | $B$ never grows on $X$ | wrong function: at $x = (-2, 1)$, inside the level set of $\alpha_1$, $B$ grows from 193,158.0 to 193,658.9; near the data, at $(0.026, -0.0023)$, from 32.6304 to 32.6336 |
| Lorenz system (Samari et al.) | the same | wrong function: at $x = (12, 3.4, -1.8)$, inside the level set, $B$ grows from 348,855 to 353,037 (equations that fit the data); with the usual equations at $(-12, -4, 1.8)$ from 349,309 to 361,381 |
| two states (Oumer et al.) | a polynomial with $B(x^+) \le B(x)$ | impossible for every polynomial, not for other functions (R-0317, new, proof not public; it uses a ball that is never left, proven by ddma, see [R-0315](../theory/R-0315.md)) |
| five states (Oumer et al.) | the same, degree 5 | impossible for every function: the printed error box $\pm 2.173$ leads from a first state into the unsafe box in one step. The printed intervals of the matrices alone allow a much smaller error there (about 0.55), so this does not show that the system is unsafe |

*How sure.* The one-step values are computed in fractions from the printed decimals. For the first two rows the growth is at least 500.888, 0.0032, 4182.4 and 12,071.9 whatever digits were rounded off. The run of the jet engine from $(0, 2) \in X_0$ is a simulation in floating point: $B$ passes $\alpha_2 = 303{,}000$ after 39,664 steps and climbs to 451,176; the run does not enter the unsafe boxes.

*Equations that are not printed.* The paper does not print the systems of the first two examples. The usual jet engine with time step 0.001 fits the 15 printed transitions up to rounding. The usual Lorenz system does not: $x_2$ and $x_3$ miss by 0.0017, twice what rounding explains. The data fit when the two products change places, $-x_1 x_2$ in the second equation and $+x_1 x_3$ in the third; the term $1.0254\, x_1 x_2$ of the printed controller cancels exactly the first of these. That is our reading, 15 transitions do not prove it. So both versions are checked.

**The same problems, solved by ddma** (each proven in exact arithmetic):

| example | from the known system | from noisy data |
|---|---|---|
| jet engine, the printed sets, $\lvert u\rvert \le 1000$ | $u = K x$ | 400 transitions, noise $10^{-4}$ |
| Lorenz system, the printed sets, $\lvert u\rvert \le 1000$ | $u = K x$, for both versions | usual equations: 200 transitions, noise $10^{-3}$; products exchanged: no controller was proven |
| two states | all matrices of the printed intervals, degree 4, $X$ enlarged to $[-4.5, 2] \times [0, 6]$ because runs leave the printed $X$ | |
| five states, $X$ enlarged | | 60 transitions, noise 0.005, degree 2; largest error 0.019 instead of 2.173 |

Not reproduced: the search from the 15 printed transitions of one run (printed with four digits, which do not determine the cubic terms), the printed matrices $P$ and controllers as results of a search, the certificates of Oumer et al. and their figures.

## Limits

- One ellipsoid around 0 for a controller; its shape bounds what is found (at most 78.5 % of a rectangle, 52.4 % of a box in three dimensions).
- Data must excite all monomials. With a short time step the noise must be small against one step: for the jet engine (step 0.001) 200 transitions with noise 0.001 were not enough.
- High degrees with many states are out of reach (R-0314, cost).
- Continuous time is not built.
