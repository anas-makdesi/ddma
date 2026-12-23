# Control of a random system through a smaller one (Haesaert, Soudjani and Abate)

**Source:** `haesaert2017verification` (SIAM J. Control Optim. 55(4), 2017), Secs. 3-5 and App. A, read
in the journal version.
**Code:** {mod}`ddma.methods.linear_gaussian_reduction`; {class}`~ddma.core.RememberingPolicy`,
{func}`~ddma.core.probability_bounds`; theory register [R-0100](../theory/R-0100.md),
[R-0096](../theory/R-0096.md); reproduction `reproductions/sicon2017_haesaert.py`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: planned (the harness has no measure yet for answers that are probabilities; that is
  core thread 5 of wave 6).

## System class

$x^+ = A x + B u + G w$, $y = C x$ with $w \sim N(0, I)$ and unlimited inputs. The relation itself is
defined for any random system with one law per state and input; ddma computes it for this class.

## Idea

A grid on five state variables is too large. The method designs the controller on a smaller model with
one or two states, driven by the same noise, and keeps the two outputs within $\varepsilon$ of each
other with probability at least $1 - \delta$ per step. The controller carries the state $x_a$ of the smaller
model as its memory:

```python
from ddma import benchmarks, core
from ddma.methods.linear_gaussian_reduction import (
    LinearGaussianSystem,
    decoupled,
    reduced_relation,
)

office = benchmarks.get("office_building_haesaert").setup
building = LinearGaussianSystem(office["nominal"], office["noise_matrix"])
m = office["reduced_models"]["M2"]
line = core.Box([-float("inf")] * 2, [float("inf")] * 2)
small = core.LinearSystem(m["A"], m["B"], line, core.Box([-0.2], [0.2]), C=m["C"])
model, T = decoupled(LinearGaussianSystem(small, m["G"]))
r = reduced_relation(building, model, delta=1e-3)
r.epsilon  # about 0.002: the outputs stay this close, except once in 1000 steps
```

Then build a grid model of `model.system` with {func}`~ddma.core.interval_abstraction` and call
`probability_bounds(r.as_abstraction(), N, safe=..., model=grid_model, recovery=...)`; see
{doc}`../guides/random-guarantees`.

## Abstraction and relation

- *Relation* (Def. 9, kind `stochastic_simulation`): $R = \{(x, x_a) : (x - P x_a)^\top M (x - P x_a)
  \le \varepsilon^2\}$ with $M \succeq C^\top C$; *interface* $u = R_u u_a + Q x_a + K (x - P x_a)$, where
  $P A_a = A P + B Q$ and $C_a = C P$.
- $\varepsilon$ for a given $\delta$, or the other way round, from a matrix inequality (R-0100, item 4).
- When the error depends on the noise alone, $\delta$ can be computed exactly (`tail="exact"`, item 5).
- The smaller model is given by the user. The source gets it by balanced truncation of the system or of the
  system with a feedback $F$; ddma has no function for it.

## Guarantee

From a related start, the controller meets a goal within $N$ steps with probability at least that of
the grid model minus $1 - (1 - \delta)^N$, for sets shrunk by $\varepsilon$ (Thms. 3, 4; exponent
$N$: `haesaert2018robust`, Prop. 6). ddma adds an upper number for all controllers of this form
[elementary]. The numbers hold up to
rounding in double precision.

The guarantee needs independent Gaussian noise, exactly known matrices, an exact measurement of the state, and
concrete inputs without limits. ddma refuses a concrete system with limited inputs.

## Differences from the source

- $M$, $K$ and $R_u$ are found together, by one semidefinite program per value of one number
  (`vanhuijgevoort2020similarity`, Sec. 5, eq. (29), for $M$ and $K$; here also $R_u$), instead of in turns.
  That paper also optimises how the noises of the two systems are coupled: {doc}`vanhuijgevoort2020similarity`.
- The finite step uses intervals ({func}`~ddma.core.interval_abstraction`) instead of FAUST², and ddma's
  grid abstraction instead of PESSOA for the model without noise.
- The number of degrees of freedom is the rank of the noise that enters the error.

## Results in ddma

| Quantity | Source | ddma |
|---|---|---|
| two zones, $\varepsilon = 0.16$ | $\delta = 0.073$ | 0.073 with the source's bound; exact value 0.025 |
| the two systems separate, 200 steps | 4 in one run, at most 15 expected | 5.0 on average over 200 runs |
| Table 1, $\delta = 10^{-2}$, M1 to M4 | 0.982, 0.201, 1.575, 0.415 | 0.994, 0.202, refused, 0.416 with the printed $M$; 0.982, 0.077, 1.556, 0.190 with $M$ computed |
| 6 steps within 0.5 degrees, from the origin, source's gains and $\varepsilon$ | at least 0.684 | at least 0.795 |
| the same, gains computed by ddma, $\delta = 10^{-6}$ | | at least 0.998 (simulated 0.999) |

The large step in the last row has a simple reason. The heating input acts directly on the measured temperature,
so a gain $K$ exists that nearly cancels the output error at every step. ddma then gets
$\varepsilon = 0.002$ where the source has 0.2.

## What ddma found when checking the source

- Sec. 5.3 says "2 degrees of freedom"; Table 1 needs 3.
- With $F$ as printed in App. A, $A + B F$ is unstable (spectral radius 2.01); $A - B F$ is meant.
- Sec. 5.2 prints $B_{22} = 0.60$ for the second zone; 0.060 fits the rest of the example.
- The printed $M$ for M3 violates $M \succeq C^\top C$ by the rounding of its digits.

Not reproduced: the column $\delta = 1$ of Table 1, FAUST²'s numbers, and the noise sequence of Fig. 3
(`docs/REPRODUCTION.md`).
