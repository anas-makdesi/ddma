# Safe for k steps when the noise is only known from samples (Wu, Wagner, Ong and Xue 2026)

**Source:** `wu2026pac` (HSCC 2026, doi:10.1145/3801146.3805678, arXiv:2603.01918), Lemma 2, Thm. 2, program (4); `dietrich2025datadriven` (arXiv:2504.06541), Thm. 1, a test with fresh samples; `clopper1934use`, the bound from a count.
Theory register [R-0325](../theory/R-0325.md).
**Code:** {mod}`ddma.methods.noise_certificates`, {func}`ddma.core.check_with_noise_samples`, {class}`ddma.core.SeldomLeft`; reproduction `reproductions/hscc2026_wu.py`; tests `tests/test_noise_certificates.py`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because the answer is a set with a probability for a number of steps, under a law that is only known from samples, and no task of the comparison asks for that.

## Problem

The equation $x^+ = f(x, w)$ is known. The noise $w$ is drawn anew at every step from a law that nobody knows, but you have independent samples of it. Find a set of states from which the next $k$ steps stay in a safe set with a stated probability. It must hold for **every** state of the set, not for most.

## Idea

1. Fix a set $S$. A noise value is *good* if it leads no state of $S$ out of $S$. For one noise value this is a question without chance, and sums of squares answer it for all states at once.
2. Try many samples. If all of 688 are good, then a new noise value is bad with probability at most 0.01 (confidence 0.999). The confidence is about the samples: at most one set of samples in a thousand is so unlucky that the bound is wrong.
3. From any state of $S$, one step stays in $S$ with probability at least 0.99, and then the same is true again. Ten steps: $0.99^{10} = 0.904$.

The paper finds $S$ and draws its bound from the same samples. ddma uses one part of the samples to find $S$ and the others to count. That needs fewer samples, the search may be rough, and samples for which no proof is found simply count as failed.

| $\zeta$ (the paper's $\epsilon$) | samples of the paper, 15 coefficients | samples for the count in ddma |
|---|---|---|
| 0.1 | 439 | 66 |
| 0.05 | 877 | 135 |
| 0.01 | 4,382 | 688 |

The samples for the search come on top (200 in the example below). In the paper the number grows with the number of coefficients; the count does not.

## Guarantee

{class}`~ddma.core.SeldomLeft`, with {meth}`~ddma.core.SeldomLeft.safety` for a number of steps. It rests on independent draws of one law, for the samples and for the noise of every step. It is not a {class}`~ddma.core.Certificate`: that one holds for every disturbance and for all times.

## Use

```python
import numpy as np
from ddma.core import Box, Ellipsoid, PolynomialSystem
from ddma.methods.noise_certificates import find_safe_set

system = PolynomialSystem.of(
    lambda x, u, w: [
        x[0] + (x[1] + x[0] * w[0]) * 0.1,
        x[1] + (-x[0] + x[0] ** 3 / 3 - x[1]) * 0.1,
    ],
    Box([-1.07] * 2, [1.07] * 2),  # the safe set and all states one step after it
    n_w=1,
)
samples = 1.2 * np.random.default_rng(0).beta(20, 20, (1000, 1)) - 0.6  # measured noise
safe = Ellipsoid(np.eye(2))  # the disc of radius 1

found = find_safe_set(system, samples, safe, search=200)  # needs CVXPY
found.failed, found.zeta  # of the 800 samples that were counted
found.chance(5)  # for the next five steps, from every state of the set
found.safety(5, safe)  # the guarantee
```

If you have a function $V$ and a level already, {func}`~ddma.core.check_with_noise_samples` does the count alone. It takes every system without free inputs and every $V$ that {func}`~ddma.core.check_certificate` takes. $V$ and the level must not depend on the samples that are counted.

## Reproduction

The paper reports $V$, the share of the safe set that its set covers.

**The value depends on the draw.** Only the few most extreme samples matter, and the paper does not say which draw it had. So the script takes several draws. It also calculates how large $V$ can be at most: a set that no sample leads out of is also kept when one sample comes again and again, so every state of it must have a run that stays in the safe set under the most extreme sample, repeated for ever (by simulation from 1,000 random first states, so about ±0.01).

*Van der Pol, degree 4 (Table 1).*

| $\epsilon$ | 0.5 | 0.4 | 0.3 | 0.2 | 0.1 | 0.05 | 0.01 |
|---|---|---|---|---|---|---|---|
| $V$ printed | 0.8579 | 0.7385 | 0.7144 | 0.7388 | 0.6911 | 0.6652 | 0.6452 |
| $V$ here, 5 draws | 0.775 to 0.863 | 0.775 to 0.863 | 0.775 to 0.863 | 0.775 to 0.820 | 0.775 to 0.820 | 0.775 to 0.793 | 0.732 to 0.774 |

The trend is the same: more samples, a smaller set. The sets here are mostly larger. Likely reasons: ddma uses one multiplier per sample where program (12) of the paper shares one, and multipliers of a higher degree (the paper does not print its degrees).

*Higher degrees (Tables 2 and 4).* Van der Pol, $\epsilon = 0.2$: degree 6 gives 0.824 to 0.861 (printed 0.7283), degree 8 gives 0.829 (0.7030). Lotka-Volterra, $\epsilon = 0.1$: degree 4 gives 0 to 0.718 (printed 0), degree 6 gives 0 to 0.831 (0.7270). Here the draw decides everything: with one sample below $-0.5$ the second state grows near $x_1 = 0$ and no set can be kept. For the numbers of samples in Table 4 this happens in 17, 26 and 36 % of all draws.

*Other systems (Table 5), $\epsilon = 0.1$, one draw.*

| example | $V$ printed | $V$ here | at most |
|---|---|---|---|
| 4 | 0.8571 | 0.984 | 0.99 |
| 5 | 0.5286 | none found | 0.83 |
| 6 | 0.8521 | 0.786 | 0.98 |
| 7 | 0.8633 | 1.000 | 1.000 |
| 8 | 0 | 0 | 0 |
| 9 | 0 | 0 | 0 |
| 10, six states | **0.9692** | 0 | **0** |

*All noise values.* The paper also looks for sets that no possible noise value leads out of. It prints 0 for Lotka-Volterra and for examples 4 and 5. That fits: with the largest noise value repeated, no run stays, so there is no such set. For example 6 ddma proves a set with share 0.763 (printed 0.8312).

**The printed 0.9692 for the six-state example does not fit its equations.** The noise there has standard deviation 0.5 and enters the first state. Among 699 samples there are about 30 below $-1$ or above 1. When the most extreme one comes again and again, all of 1,000 simulated runs leave the ball of radius 1. So no set of this kind exists for such samples (R-0327, new, proof not public). Only about one draw in $10^{14}$ has no sample beyond $\pm 1$. A likely reason is a solver answer that is zero up to rounding: our solver returns such answers too, and ddma refuses them.

*The second program of the paper* (Tables 3 and 5, a function whose mean hardly grows) answers a smaller question: one step, from one given state. It is only in the reproduction script. The differences between the columns "known law" and "samples" are the paper's $\tau = 0.01$, as printed. The values themselves are lower here (better) for degrees 4 and 6, 0.2852 and 0.2060 against 0.5056 and 0.2920, and slightly higher for degree 8, 0.1669 against 0.1552. (Here the coefficients are bounded one by one, as in program (13). With their length bounded, as in (15), the known law gives 0.2852, 0.2242 and 0.1888.) The proof of the sample number (11) behind this program uses an inequality that is false when the features are longer than 1, so (11) is not proven as printed and can be too small in general (R-0326, new, proof not public). We do not show that it is too small in the paper's examples; for van der Pol a finer estimate suggests that it is enough. Counting answers the same question directly: from $(0.45, 0.75)$ none of 1,000 samples leads out of the safe set, so one step is safe with probability at least 0.993.

**ddma on the first example.** 200 samples to find the set, 800 to count, none failed: the set covers 0.768 of the disc, a step leaves it with probability at most 0.0086, and five steps are safe with probability at least 0.957. It takes about a second. The paper's Table 1 has 453 s for $\epsilon = 0.01$ (another computer).

Not reproduced: see `docs/REPRODUCTION.md`.

## Limits

- $(1-\zeta)^k$ falls with $k$: with $\zeta = 0.01$ it is 0.37 after 100 steps. For all times it says nothing.
- The noise must be independent from step to step and have the same law as the samples. {func}`~ddma.methods.noise_certificates.find_safe_set` uses the first samples for the search, so they must not be sorted, and trying again until the count looks good breaks the confidence.
- The set must be kept by *almost every* noise value. Where a typical noise value leads some state out, there is no such set, although runs may be safe for a long time.
- The count needs a set with some room; `room` in {func}`~ddma.methods.noise_certificates.find_barrier` gives it.
- Few states: degree 4 with three states takes seconds, more is slow. No inputs, no controller search yet.
