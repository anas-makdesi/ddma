# Farjadnia et al. 2024: predictive control with tubes from measurements

M. Farjadnia, A. Fontan, A. Alanwar, M. Molinari, K. H. Johansson, "Robust Data-Driven Tube-Based Zonotopic Predictive Control with Closed-Loop Guarantees", IEEE CDC 2024, pp. 6837-6843, [doi:10.1109/cdc56724.2024.10886128](https://doi.org/10.1109/cdc56724.2024.10886128) (`farjadnia2024robust`), read as [arXiv:2409.14366](https://arxiv.org/abs/2409.14366).

A linear system with noise is known only from an experiment. The method plans again at every step with one simple model, keeps the real state in a tube around the plan, respects limits of state and input for ever, and settles at a set-point. ddma's version proves each of these claims; two steps of the paper had to be replaced ({mod}`ddma.methods.tube_predictive`; proofs on [R-0397](../theory/R-0397.md) and [R-0398](../theory/R-0398.md)).

## Status

- MATLAB: planned (later stage).
- Comparison: registered (`ddma.tube_predictive.safety`) for the safe set; the comparison has no task yet that asks how fast a state settles.

## An example by hand

$x^+ = a\, x + u + w$, and the experiment leaves $0.9 \le a \le 1.1$ open; $|w| \le 0.1$, $|x| \le 2$, $|u| \le 1$. The plan uses $a = 1$. What it misses is at most $0.1 \cdot 2 + 0.1 = 0.3$. With $u = \bar u - (x - \bar x)$ the state is never more than 0.3 from the plan, so the plan may use $|\bar x| \le 1.7$ and $|\bar u| \le 0.7$. From $x = 2$ the plan is $1.7 \to 1.0 \to 0.3 \to 0$. The first input is $-0.7 - 0.3 = -1$. In the worst case the next state is $1.1 \cdot 2 - 1 + 0.1 = 1.3$, exactly 0.3 above the plan.

## Use

```python
import numpy as np
from ddma.core import Box
from ddma.methods.tube_predictive import TubeController, design_tube

# an experiment on x+ = [1 1; 0 1] x + [0.5; 1] u + w, which the method does not know
rng = np.random.default_rng(0)
A, B = np.array([[1, 1], [0, 1]]), np.array([[0.5], [1]])
noise = (np.array([-0.03, -0.03]), np.array([0.03, 0.03]))
x, u = rng.uniform([-7.5, -2], [0.5, 2], (200, 2)), rng.uniform(-1.3, 1.3, (200, 1))
x_next = x @ A.T + u @ B.T + rng.uniform(*noise, (200, 2))

design = design_tube(
    x,
    noise,
    Box([-7.5, -2], [0.5, 2]),  # limits of the state
    Box([-1.3], [1.3]),  # limits of the input
    inputs=u,
    successors=x_next,
    x_s=[0, 0],
    R=[[0.01]],
)
design.half_widths  # half-widths of the tube

control = TubeController(design)
step = control.step([-5, -2])
step.input, step.source, step.nominal
control.guarantee  # safe for ever from here
control.settles(0.1).claim.steps  # near the set-point for good after so many steps

starts = design.starts()  # a polytope of safe starts
starts.contains([[-4, 0], [0.4, 1.9]])
```

- **The set-point.** The nominal model must rest there, so the pair of `x_s` and its input is moved to the nearest such pair (`design.x_s`, `design.u_s`). Without a wish ddma takes the point with the most room.
- **No tube fits.** {class}`~ddma.methods.tube_predictive.TubeNotFound` says which step failed. More or better excited data, smaller limits or another gain `K` can help.
- **Planning** needs CVXPY (`pip install 'ddma[sdp]'`). Every plan is proven before it is used; if the solver fails, the old plan goes on.
- **Your own set of models:** pass `models`, a (constrained) matrix zonotope from {doc}`alanwar2023datadriven`.

## The paper's examples

`reproductions/cdc2024_farjadnia.py`, 8 seconds, no download. The authors published their code with its saved numbers (MIT licence), so both runs can be repeated with their data, tube, gain and noise.

| | paper, saved run | ddma |
|---|---|---|
| Example 1, 15 steps from $(-5, -2)$ | states and inputs of Figs. 1(b), 1(c) | equal to $2 \cdot 10^{-7}$ |
| Example 2, a building, 188 steps | states and inputs of Figs. 2(b), 2(c) | equal to $10^{-4}$ (states) and $10^{-3}$ (inputs) |
| Table in Fig. 1(a): limits of the plan, $\alpha$ | 0.0678 | equal |
| Table in Fig. 2(a): limits of the plan | wall temperature within $20.5 \pm 1.25$ °C in the paper | the saved limits are equal with $20.25 \pm 2$ °C, as in the code |

The runs follow the cost of the code, $\lVert x \rVert + 0.01 |u|$. With $\lVert x \rVert^2$, as printed, Example 1 differs by up to 0.19.

**ddma on Example 1**, with the paper's data, noise and limits: the proven tube has the half-widths $(0.124, 0.118)$, half of the printed ones, because ddma uses the smaller, constrained set of models. From $(-5, -2)$ the end rule takes over at step 7, and from step 8 on the state is proven to be near the set-point for good (within the tube and 0.1). With the paper's own set of models the tube would be $\pm 0.54$ wide and does not fit, since $x_1 \le 0.5$.

## Where the paper does not hold

1. **Lemma 2** can give a set that is too small. [R-0397](../theory/R-0397.md) has an example by hand: the lemma allows a mismatch of 4.33, the true one is 5. With the middle model and twice the radius the lemma would hold.
2. **The set $\mathcal{S}$ of Example 1 is not a tube.** There is a nominal plan within all limits of the paper's problem (12), and noise within its bound, along which the true system is outside $\bar x + \mathcal{S}$ after two steps, by 0.12. After seven steps another one has $x_1 = 0.90$; the limit is 0.5. The runs in the paper do not show this: their noise and plans are not the worst ones. The set is also smaller than what the paper's own formulas need, even without $\mathcal{Z}_\epsilon$.
3. **Assumption 5(iii)**, on which the proof of stability rests, fails in Example 1 for the nominal model in use: the largest eigenvalue is $+0.857$ where at most 0 is needed. Without the stage cost it is $-0.143$, so the gain is stabilising; only the weights do not fit together.
4. **The stage cost** of the examples contains $\lVert x \rVert$ (code) and $|u|$ (paper and code), not squares. The theorem is stated for squares.
5. **Example 2.** Assumption 4 asks for one gain that stabilises every model of the paper's set $\mathcal{M}_D$; some of them are unstable with the printed gain (spectral radius up to 1.034). The set $\mathcal{M}_D$ is larger than the set of models that explain the data, so this does not mean that the building could be unstable. The set-point is not an allowed nominal pair: the inputs left for the plan start 0.36 °C above that of the set-point, so Assumption 5(ii) fails for every $\alpha > 0$; the saved one is 0.0056. The data were taken at inputs between 25.00 and 25.01 °C, while the run uses 28.7 to 39.7 °C.

The idea of the paper is sound, and its proof goes through once the error set is right (R-0398). ddma does not claim a proven controller for Example 2: with data from so small a range of inputs, too much is left open.

## In the comparison

The certified set is `design.starts()`. On the quick runs: `thermal_two_zone` 100 % of the safe set, as with the grid methods, with 14 corners in place of a grid; `dc_motor_lavaei` 100 % (no noise). On `dc_motor_pola` no tube fits: the current must stay above 0.05 and the tube needs 0.12 on each side, so the plan must rest at 0.17 or more, but the largest input holds only 0.168. The grid methods certify 98 % there. A tube around a point of rest is the wrong tool for a safe set that has no such point well inside.

## Limits

- Linear, constant systems; the state is measured exactly; noise with a known bound.
- One box of errors for all allowed states and inputs. Large limits make a large tube.
- A tube is never thinner than about a hundred-thousandth of the limits, also without noise.
- $2^{n_x + n_u}$ corners; safe starts for two and more states, in practice up to three or four.
- Safe at the sampling instants, not between them.

## Later work

Searched on 2026-12-31 (the papers that cite this one in OpenAlex, the authors' later papers, and two rounds of web search). `quartullo2026data` replaces the matrix zonotope by interval matrices, avoids the distance to the data, and lets the bound of the mismatch follow the planned states and inputs; `ghiasi2025safe` also bounds it along the plan, with a tube that shrinks; `farjadnia2026bilinear` extends the method to bilinear systems. None of them says that Lemma 2 fails.

## Not reproduced

The computing times in the text (40, 78.26 and 0.15 minutes, one computer and three toolboxes) and the runs of the two older methods (ZPC in Fig. 1, TZDDPC in the text).
