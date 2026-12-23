# Symbolic models from Gaussian processes (Hashimoto et al. 2022)

**Source:** `hashimoto2022learning` (Hashimoto, Saoud, Kishida, Ushio and Dimarogonas,
"Learning-based symbolic abstractions for nonlinear control systems", Automatica 146, 2022,
110646), read in full as arXiv:2004.01879, version 4 of 4 August 2022, on 2026-12-23, and
compared with a copy on an author's website dated 25 August 2022 (marked "Preprint submitted to Automatica"; the
publisher's own page could not be opened). That copy has the same model, printed settings and numbers, so every remark below on the main text holds for
it too; it leaves out the appendices, Table 1 and the memory figure and points to the arXiv version for them. Numbers and equations below are those of version 4. Error bounds:
`srinivas2012information`, `reed2025error`. Theory register: [R-0123](../theory/R-0123.md).
**Code:** {mod}`ddma.numerics.rkhs_regression`
({class}`~ddma.numerics.rkhs_regression.NoisyGaussianProcess`,
{class}`~ddma.numerics.rkhs_regression.RadialKernel`), {mod}`ddma.methods.gp_abstraction`
({class}`~ddma.methods.gp_abstraction.GPOracle`,
{func}`~ddma.methods.gp_abstraction.safe_exploration`); comparison recipe
{mod}`ddma.methods.gp_abstraction_recipe`; reproduction
`reproductions/automatica2022_hashimoto.py`; tests `tests/test_rkhs_regression.py`,
`tests/test_gp_abstraction.py`.

First method of wave 9 (models learned from noisy data).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.gp_abstraction.safety`).

## System class

$x^+ = f(x, u) + d(x) + v$, $|v_i| \le \bar v_i$. The part $f$ is known, $d$ is not. About each $d_i$ one knows a
kernel and a bound $B_i$ on its norm in the function space of the kernel (Assumption 2). $B_i$ is prior knowledge: data can
refute it, never prove it.

## Method

1. **Learn.** Gaussian process regression of $x^+_i - f_i(x, u)$ gives a mean and a standard deviation.
2. **Bound.** $|d_i - \mu_i| \le \beta_i \sigma_i$ at every point, with certainty and not only with some probability (Lemma 2). The
   intervals from the first 1, 2, ..., $T$ data are intersected, so more data never hurt. ddma also offers the bound of Reed
   et al. 2025, which is much smaller when the data are noisy (0.057 against 0.172 on average in the example below).
3. **Abstract.** The successors of a cell are the cells that meet known part + range of $d_i$ over the cell + noise.
4. **Solve** a safety game or any other game on the grid (Alg. 1).
5. **Explore.** Stay in the winning set, apply the allowed input whose predicted next state is least known, learn, repeat
   (Algs. 2 to 5).

**Example.** Drag of a car between 15 and 25 m/s: $d(v) = -(60 + 1.2 v + v^2)/1000$. With 300 exact observations and $B = 2$
(true norm 1.19, Matérn 3/2 kernel, length scale 1) $d$ is known within 0.009 on average.

## What ddma does differently

- **One margin per coordinate and per cell** in place of Def. 5, which adds $\sigma_v + L_f \varepsilon + L_i \sqrt \varepsilon + \eta_x$ on
  each side of every coordinate. The printed form is kept as {func}`~ddma.methods.gp_abstraction.definition5_box`.
- **The regulariser is separate from the noise bound**, so exact data are possible.
- **The first state must lie in the first invariant set.** Alg. 2 only asks that the set is not empty (R-0123, item 7).
- The loop can go on after a round without progress (`patience`); Alg. 2 stops at once.

## Guarantee

"x lies in the cell" is a feedback refinement relation, given the bounds $B_i$ and $\bar v_i$. A controller found on the grid works
on the system. With `clip` (a range that a coordinate is assumed to keep, such as the speed of the car in front) the guarantee is
conditional on that range. Floating point, not outward rounded.

## Complexity

Regression $O(T^3)$, each query point $O(T^2)$; the queries are the distinct cells of the axes $d_i$ depends on (50 in the example,
not 500,000). Abstraction $O(|Q| |P|)$, then the game.

## Comparison harness

`ddma.gp_abstraction.safety` learns the unknown part of two entries from 300 transitions: the friction of `acc2d_l4dc`, the terms in
$x_1^2, x_1^3$ of `jet_engine_lavaei`. It is told the affine part, which other data-driven methods are not, and 1.5 times
the exact norm. Safe-set fraction, larger is better, quick preset (20 cells per axis):

| method | told | data | `acc2d_l4dc` | `jet_engine_lavaei` |
|---|---|---|---|---|
| `ddma.gp_abstraction.safety` | affine part, norm bound | 300 | 0.905 | 0.144 |
| `ddma.symbolic.bounded_derivatives` | derivative bounds | 2000 | 0.895 | 0 |
| `ddma.symbolic.monotone` | signs | 2000 | 0.335 | 0 |
| `ddma.matrix_zonotope.polynomial.safety` | degree of the polynomial | 100 | 0.905 | does not apply |
| `ddma.jacobian_image.safety` | the whole map | | 0.905 | 0.187 |

No simulated run left a winning set. On the jet engine some is lost because the ranges of the known part $x_1$ and of $d_1(x_1)$ over
a cell are added although both depend on $x_1$; the gap closes with finer cells (0.241 against 0.289 at 40 cells, 0.320 against 0.345 at 80).

**The same prior in another form.** On the source's example with the same 30 observations, a bound on the *derivative* of $d$
([bounded derivatives](makdesi2023bounded.md)) wins 391,934 of 500,000 cells, the norm bound 209,954; the exact $d$ wins 392,426.
Between observations a derivative bound limits the function everywhere, while the norm bound leaves $\pm 2$ away from the data.

## Reproduction (`reproductions/automatica2022_hashimoto.py`)

The example is a car that follows another one (Sec. 6). **The printed settings cannot give the printed results:**

1. The kernel is named "squared exponential". Its function space contains no polynomial except 0, so the drag has no finite norm and
   $B_2 = 2$ is not a bound. The formula printed for the kernel, $e^{-|x - y|}$, is a different kernel; for it the norm is 1.262 and $B_2 =
   2$ is right.
2. Def. 5 adds 2.17 m/s (2.26 for $e^{-|x-y|}$) to each side of the next speed. The car can change its speed by at most 1 m/s
   per step, so no speed is safe, even if the drag were known exactly.
3. The regression uses the noise bound 0.2 for every coordinate. Then no sound bound on the drag gets below 0.2 here, and the
   source's comparison "without learning" has 0.205.
4. The printed safe set excludes the start $(20, 20, 60)$; the figure shows the opposite inequality. Mode 1 is printed as $x_3 \le 60$, the
   figure shows $x_3 \ge 60$.
5. The lattice with $\eta_x = 0.2$ has 522,801 points. The figures show sets that fill a large part of it, but at most 44,000 points are reported.

**With settings that work** (Matérn 3/2 kernel, $B = 2$, noise only where it acts, margins per cell, leader in $[17, 25]$ m/s, distances
above 80 m counted as 80 m) ddma runs the source's control experiments on a grid with the same step of 0.2:

| experiment | source | ddma |
|---|---|---|
| cells of the invariant set, first to last round | 18,500 to 41,300 in 10 rounds | 209,954 to 210,037 in 4 rounds; 239,592 when 5 rounds without progress are allowed |
| no learning, drag anywhere in $[0.30, 0.71]$ | 36,000 | 388,235 |
| drag known exactly | not given | 392,426 |
| $B$ = 2, 50, 200 | 41,033, 40,210, 32,617 | 1000 equally spaced observations (finer settings): 392,426, 391,934, 389,929; 300 random ones: 392,066, 0, 0 |
| always safe, speed 22 m/s or time gap 2.4 s within two steps | one run | 35,213 winning cells of 240,000 on a finer grid (leader in $[17, 23]$ m/s); 50 runs of 200 steps meet it |

What this says about the source's claims:

- **Learning helps only a little here.** Even with the drag known exactly the set is 1.1 % larger than with the fixed range (the source
  reports about 15 %), because the drag varies little. ddma's safe exploration stays below the fixed range (239,592 against
  388,235): it knows nothing about speeds it has not visited, while the fixed range is told the largest and smallest drag.
- **A larger $B$ gives a smaller set, as in Table 1**, and it asks for more data: with $B = 50$ and 300 random
  observations, whose largest gap is 0.2 m/s, nothing is left.

Not reproduced: the sizes themselves, run times and memory ("Not yet reproduced" in `docs/REPRODUCTION.md`).

## Related work

The papers that cite the source (73 on OpenAlex, abstracts read on 2026-12-23) do not mention these problems. Tighter sure bounds:
Maddalena, Scharnhorst and Jones 2021 (`maddalena2021deterministic`), whose Sec. 5.1 finds the bound of Lemma 2 more conservative than theirs,
and `reed2025error`, which ddma has. With random noise the same idea gives an interval model: `skovbekk2025formal` (planned).
