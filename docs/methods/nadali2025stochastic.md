# Moving a controller between random systems with networks (Nadali, Trivedi and Zamani 2025)

**Source:** `nadali2025stochastic` (Nadali, Trivedi and Zamani, "Stochastic neural simulation
relations for control transfer", NeuS 2025, PMLR 288), read on 2026-12-23 in the version on the
conference's site; the version in the proceedings was not compared.
The guarantee follows `lavaei2019compositional`, Thm. 3.6, read in arXiv 1801.10505. Theory register:
[R-0115](../theory/R-0115.md).
**Code:** {mod}`ddma.methods.stochastic_neural_simulation`; reproduction
`reproductions/neus2025_nadali.py`; tests `tests/test_stochastic_neural_simulation.py`.

Wave 8 of the abstraction-methods plan, roadmap M2.29.

```{warning}
The theorem of the source cannot be applied: two of its conditions exclude each other (R-0115, item 1).
ddma has the method with a corrected guarantee, which holds for a **set number of steps**. The correction is
elementary and waits for review.
```

## Status

- MATLAB: planned (full parity, later stage; the relation kind is in both languages).
- Comparison: planned (once the rule for comparing methods whose answer is a probability is
  decided, comparison phase).

## What it answers

A controller exists for a simple random system (the *source*). A second system (the *target*) is to do the same.
Two networks are trained: an interface $u = K(x, \hat x, \hat u)$ that turns the source's input into one
for the target, and a function $V(x, \hat x)$ that is large when the outputs are far apart. If $V$ grows little on
average whatever the source does, then the outputs stay within $\varepsilon$ with a proven probability, **for every
source controller**.

```python
import numpy as np
from ddma.methods.stochastic_neural_simulation import GapModel, certify_transfer, fit_transfer

# a car with speed as a second state follows a point that moves; coordinates (position gap, speed)
noise = np.diag([2 * 0.01**2, 0.01**2])  # covariance per step, both systems together
model = GapModel(
    [[1, 0.1], [0, 1]], [[0.005], [0.1]], [[-0.1], [0]], noise, [0.5], [0.2], [0.3]
)
V, interface = fit_transfer(model, 0.4, rng=np.random.default_rng(1), rounds=5000, batch=512)
certificate = certify_transfer(V, interface, model, 0.4, tolerance=1e-3)
certificate.failure([[0.0, 0.0]], 20)  # the gap reaches 0.4 within 20 steps at most this often
```

`certificate.as_abstraction(target, source, joint, steps, v0)` gives the relation record (kind
`stochastic_simulation_function`, with precision $(\varepsilon, \delta)$ for the whole run).

## Guarantee

With $V \ge \ell$ wherever the gap is $\varepsilon$ or more, and $E[V^+] \le \kappa V + c$ wherever $V < \ell$, the
probability that the gap reaches $\varepsilon$ within $T$ steps is at most
{func}`~ddma.methods.stochastic_neural_simulation.run_bound` (R-0115, item 2). For $\kappa = 1$ this is about
$(V_0 + cT)/\ell$: **each step costs $c / \ell$**, so the bound loses its value on long runs.

What it depends on:

- The systems and the law of the noise are known, and the noise is independent from step to step.
- It counts until a system leaves its state set, or a coordinate that is not a gap leaves the limits given in
  `GapModel`. What happens after that is not covered.
- Training gives no guarantee. {func}`~ddma.methods.stochastic_neural_simulation.certify_transfer` proves the
  numbers over all states and inputs, up to rounding in double precision.

## What differs from the source

| Source | ddma |
|---|---|
| $V$ falls by $\delta > 0$ on average at every grid point, guarantee for all times | $V$ may grow by $c$ per step, guarantee for $T$ steps |
| conditions at grid points, Lipschitz constants between them | cells that are split where needed, with linear bounds of the interface (R-0115, item 5) |
| average over samples of the noise (Chebyshev) | exact average for Gaussian noise; for samples, {func}`~ddma.methods.stochastic_neural_simulation.samples_needed` and {func}`~ddma.methods.stochastic_neural_simulation.grid_slack` (item 3) |
| $V$ is a ReLU network of the two states | $V$ is a sum of exponentials in fewer coordinates (gap and speed for the vehicle) |
| $V$ is trained towards a function of the gap | both networks are trained together on the inequality itself |

Samples are possible but expensive: an error $\delta$ in the average costs $\delta T$ over the run, and
$\delta = 0.001$ takes several million samples. The proof on cells is limited to systems whose gap follows a
linear model up to a bounded rest (`R`); it was tried with up to three coordinates.

## Reproduction

The source prints the parameters of three cases, but not the laws of the noise. Networks and code were not found.

**The printed parameters.** At the printed distance between the starts, condition (2) of the source limits what
Thm. 10 can give. In all three cases conditions (7) and (12) exclude each other.

| case | printed probability | at most possible by Thm. 10 |
|---|---|---|
| 1D-2D vehicle | 0.9467 | 0.9005 |
| 3D-5D vehicle | 0.9287 | 0.9047 |
| single to double pendulum | 0.8567 | 0.9005 |

In the first two cases there are also starts and inputs, inside the printed sets, for which the gap leaves the
printed band without any noise: the vehicle cannot brake fast enough.

**The corrected guarantee**, with networks trained here and noise sizes of our own (0.005 per state for
the vehicle, 0.0005 for the pendulum, read off Figs. 3 and 5). With 0.005 a plain linear feedback leaves the band 0.1 in 0.2 % of 10,000
runs; the source reports 0.03 %.

| case | gap stays below | steps | proven probability |
|---|---|---|---|
| vehicle | 0.3 (source 0.1) | 50, 200, 2,500 | 0.993, 0.978, 0.750 |
| pendulum | 0.1 (as the source) | 50, 200, 2,000 | 0.999, 0.996, 0.958 |

The last number of steps is the length of the source's runs. In 10,000 simulated runs of that length with a
proportional controller neither gap left its band. The trained interface uses the band it is given: for the vehicle the
largest gap of a run is 0.13 on average, against 0.06 for the linear feedback, for which nothing is proved.


How narrow could the band of the vehicle be, for every source controller? A dynamic program on a coarse grid (an estimate,
not a proof) gives for the best interface against the worst source inputs:

| gap stays below | 10 steps | 50 steps | 200 steps |
|---|---|---|---|
| 0.1 | 0.98 | 0.09 | 0.00 |
| 0.15 | 1.00 | 0.99 | 0.91 |
| 0.2 | 1.00 | 1.00 | 1.00 |

So with this noise the source's band 0.1 cannot be guaranteed for long runs, whatever the method.

## Known issues of the source

- **(7) with (12).** At the grid point with the smallest $V$ the average cannot fall by $\eta + \delta$, because the
  next state lies in some cell too. So Thm. 10 speaks of no pair of networks. This was checked by a proof
  (R-0115, item 1), not with the authors' networks.
- **(12)** is printed with "$+1$" where the proof has "$+e/2$", and misses the term for $K$'s dependence on $\hat u$.
- **Thm. 10** states a gap of $\alpha(\varepsilon)$; the proof gives $\varepsilon$.
- **(11)** treats the $N \hat N$ combinations of $N$ and $\hat N$ noise values as independent, and its confidence is for one
  grid point, not for all together.

## Not reproduced

- The three printed probabilities (see above), and the counts of runs that leave the band (3, 52 and 867 of 10,000), since the laws of the noise are not
  printed.
- The 3D-5D vehicle with a guarantee, the marine vessel (the source claims none there), and run times.
