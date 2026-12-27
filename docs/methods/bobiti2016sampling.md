# Certificates from sampled steps and slope limits (Bobiti and Lazar 2016, Aminzadeh et al. 2024)

**Source:** `bobiti2016sampling` (arXiv:1609.00302), Thm. III.4, Algorithms 1 and 2, Sec. V; `samari2026datadriven` (arXiv:2607.27908), Thms. 2 and 7; `aminzadeh2024physics` (arXiv:2412.03932v2), (4), Thm. 2, Table 1. Also checked: `basu2026fast` (arXiv:2609.39221v2), Thm. 3.3, Sec. 4.
Theory register [R-0319](../theory/R-0319.md).
**Code:** {mod}`ddma.methods.sampled_certificates`, the rule `"samples"` of {func}`ddma.core.check_certificate`, {class}`ddma.core.SystemFromSamples`; reproductions `reproductions/arxiv2016_bobiti.py`, `reproductions/arxiv2024_aminzadeh.py`, `reproductions/arxiv2026_basu.py`; tests `tests/test_sampled_certificates.py`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.sampled_certificates.safety`: one ellipsoid with $u = K x$ from 1,000 transitions and the entry's slope bounds, on entries with at most four states and 0 inside the sets). Proven on three entries; for `jet_engine_lavaei`, `lorenz_tac` and `double_integrators_ghasemi` nothing was found.

## Problem

The equations of a system are not known. You can look at single steps, from recorded data or by asking a simulator or an experiment, and you know limits of the slopes: how much the next state changes at most when the state or the input changes a little. Prove that runs never enter a forbidden set, at every state and without "with probability".

## Idea

1. At a sampled state the inequality has a margin. Over a distance it loses at most slope times distance.
2. The papers after Bobiti and Lazar use one slope for all states and an even grid (or a random half of it). The place with the smallest margin decides how fine the grid is everywhere.
3. Bobiti and Lazar make the boxes finer only where it is needed. ddma does this for an unknown system, with one interval per coordinate for the slope of the *whole* inequality, and also with inputs, controllers and disturbances. It asks for a step only where one is missing.

## Guarantee

A {class}`~ddma.core.Certificate` as on the page {doc}`../guides/certificates`. It holds for every state and every system that has these slopes and these steps. The guarantee names the slope limits as given. If yours are estimated, pass a `slope_assumption` that says so.

## Use

```python
import numpy as np
from ddma.core import Box, SystemFromSamples, TransitionData
from ddma.methods.sampled_certificates import find_controller

rng = np.random.default_rng(0)  # recorded data of a system that is not known
x, u = rng.uniform(-1, 1, (200, 2)), rng.uniform(-3, 3, (200, 1))
y = x @ np.array([[1, 0.1], [0, 1]]).T + u @ np.array([[0, 0.1]])
y[:, 1] += 0.02 * np.sin(x[:, 0])

system = SystemFromSamples(
    Box([-1, -1], [1, 1]),
    input_space=Box([-3], [3]),
    data=TransitionData(x, u, y),
    slope_lo=[[1, 0.1, 0], [-0.02, 1, 0.1]],
    slope_hi=[[1, 0.1, 0], [0.02, 1, 0.1]],
    disturbance=Box([-1e-9] * 2, [1e-9] * 2),  # for the rounding of the recorded numbers
)
found = find_controller(system)  # needs CVXPY
found.problem.controller.K, found.problem.decrease.level
found.safety(Box([-1, -1], [1, 1]))  # inside the ellipsoid for ever
```

`find_barrier(system, start, avoid)` separates first from forbidden states, `largest_level(system, V, high)` finds how far a given $V$ goes. `recording(system)` keeps the steps that were asked for, so that a second question does not ask them again.

## Reproduction

**Bobiti and Lazar 2016.** The printed levels hold. ddma proves "no run leaves $\{W \le L\}$" from single steps. That is a part of the paper's claim (runs also go to 0), and the paper's samples are counted for another inequality with a known system, so the counts are only of the same kind.

$L$ is the smaller of two numbers: $W$ where the decrease of $V$ first fails, and $W$ on the border of the search set. Theirs are bounds from below, so they must be smaller than the values on a dense grid.

| example | decrease fails: printed, grid | border: printed, grid | samples printed | steps of ddma for $L$ |
|---|---|---|---|---|
| two states, Sec. V-A | 9.2933, 13.2 | 11.4642, 11.72 | 2,012 (3,191 in their earlier paper) | 2,579 |
| three states, Sec. V-C | 1.8584, 2.35 | 1.8459, 1.92 | not printed | 21,116 |


**Aminzadeh et al. 2024.** The paper prints equations for a *physics model* only. The real system, from which its data come, is not printed and may differ. Everything here is about the printed model: for it, the two printed functions with one state hold.

| example | samples in the paper: all, thinned | their Thm. 2, even grid, right slopes | ddma: printed $B$, own $B$ |
|---|---|---|---|
| supply and demand | 220,000, 109,971 | 254 | 9, 9 |
| logistic growth | 90,000, 45,138 | 136 | 22, 7 |

So the large numbers come from very fine grids, not from the method. Three things in the paper are not right:

- *The slope.* The condition asks for the larger of two slopes, $L = \max\{L_1, L_2\}$. The printed 0.1188 is $L_2$; $L_1$, the slope of $B$ on the unsafe states, is 1.1854 (logistic growth: 0.3415 and 0.6000). With the right one both examples still pass, because the grid is so fine.
- *The jet engine.* There it matters: $L_1$ is 7.4, printed is 0.2737. $7.4 \cdot 0.0056 = 0.041$ is more than the printed margin 0.0253, so the condition does not hold. (Even at the unsafe state where $B$ is flattest its slope is 5.0, and $5.0 \cdot 0.0056 = 0.028$.) The function itself is fine on the unsafe states. The time step is not printed; the decrease holds for 0.01 but not for 0.005 or 0.001. Runs leave the printed state set (from $x_2 = 1$ the next $x_2$ is larger), where nothing was checked, so safety for ever does not follow.
- *The thinned data.* The kept samples are said to be those where data and a physics model agree. For the two examples with one state the printed counts and distances are the ones of a coin toss for every sample (supply and demand: 109,709 to 110,323 stay in five tries, largest distance $8.0$ to $9.5 \cdot 10^{-5}$, printed $8 \cdot 10^{-5}$). This is our reading, the paper does not say it. The jet engine does not fit: 407,911 of 810,000 stay, 2,911 more than half, where a coin toss is hardly ever off by more than 1,350.

**Basu, Anand and Jagtap 2026.** Both printed claims are false.

- *Pendulum, "formally verified" from 360,000 samples.* It has no damping, and the discrete rule adds energy at every step. From $(-\pi/15, \pi/15)$, an allowed first state, the run is outside the safe set after 10 steps, with the time step 0.01 and $g/l = 9.8$ of the earlier paper `anand2023formally` (this one prints none). For the values that we tried it always leaves; for all values this is R-0320 (new, proof not public).
- *Why the numbers can't be right.* At $(0, 0)$ the pendulum stands still, so $B$ does not change there, for every $B$. The printed numbers say that it falls by at least $0.0001 - 0.0000852$ everywhere. `anand2023formally`, Remark 9, names this problem and advises to leave out a small neighbourhood.
- *Levitator.* In the printed safe set the speed is at least 42, so the position grows at every step and passes the limit 110, whatever the controller does. A misprint in the sets is likely.

Not reproduced: see {doc}`../REPRODUCTION`.

## Limits

- The slope limits must be known. From data alone they can only be guessed.
- Few states: for the three-state example 21,116 steps, for two states about 2,600.
- With a disturbance of size $w$, a proof needs a margin of about $2w$ on top.
- `find_controller` offers one ellipsoid around 0 from a linear fit. Its shape is not made for the check: for the jet engine of the comparison, where one coordinate hardly shrinks, no level could be proven.
- An inequality without room (tight, or "$V$ never grows anywhere") can't be proven this way.
