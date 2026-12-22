# Certified neural approximations of nonlinear dynamics (Mathiesen et al. 2025)

**Source:** `mathiesen2025certified` (Mathiesen, Vertovec, Fabiano, Laurenti and Abate,
"Certified Neural Approximations of Nonlinear Dynamics", arXiv:2505.15497, version 3 of 2
June 2026; no published version found on 2026-12-22), read in full on 2026-12-22: Def. 1,
eqs. (1)-(5), Prop. 1, Thm. 1, Remarks 1-4, Sec. 3.2, Secs. 4.1-4.3, Table 1, Apps. A-E. The
authors' code (github.com/Zinoex/certified-neural-approximations, commit 904d582) was read
for the constants the paper does not print. Network bounds: `zhang2018crown` (Zhang, Weng,
Chen, Hsieh and Daniel, NeurIPS 2018), Thm. 3.2, Cor. 3.3, Tables 2-3, Sec. 3.2. Theory
register: [R-0098](../theory/R-0098.md).
**Code:** {mod}`ddma.methods.neural_abstraction`
({func}`~ddma.methods.neural_abstraction.certify_error`,
{class}`~ddma.methods.neural_abstraction.NeuralAbstraction`), {mod}`ddma.methods.neural_network`
({class}`~ddma.methods.neural_network.NeuralNetwork`,
{func}`~ddma.methods.neural_network.fit_network`), {mod}`ddma.numerics.taylor`; comparison
recipes {mod}`ddma.methods.neural_abstraction_recipe`; reproduction
`reproductions/arxiv2025_mathiesen.py`; tests `tests/test_neural_abstraction.py`,
`tests/test_neural_network.py`, `tests/test_taylor.py`.

Catalogue entry #147, the first method of wave 8.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.neural_abstraction.map`, `ddma.neural_abstraction.safety`).

## Role of the network

The network **replaces the dynamics**: $N$ stands for the vector field or the update map $f$.
It is not a controller, not a certificate function and not the relation itself (other papers
of wave 8 use networks in those roles).

## System class

$x^+ = f(x, u) + w$ or $\dot x = f(x, u) + w$ with $f$ known, $w \in W$ a box (inputs are
more coordinates of the network's argument, as in the source's spacecraft example; $W$ is
added to the error, as Remark 1 suggests). $f$ must be continuous on a box $Z = X \times U$ and have affine bounds on
small boxes: it is either written with the operations of {mod}`ddma.numerics.taylor`, or its
Jacobian has known bounds. Points where $f$ is continuous but not differentiable are allowed
(the source's two non-Lipschitz examples).

## Method

1. **Train** a ReLU or leaky ReLU network on samples of $f$ with the loss of eq. (3): mean
   squared error plus $\lambda_{\max} = 10^{-3}$ times the largest error of the batch.
2. **Bound $f$** on a box from above and below by affine functions: the first-order expansion at
   the centre with a certified remainder (Prop. 1).
3. **Bound the network** on the same box by affine functions (App. D.2; Zhang et al. 2018).
4. **Compare**: where the difference stays within $\varepsilon_j$, output $j$ is certified on the
   box (Thm. 1). If not, and a point with a larger error is found, it is a counterexample.
   Otherwise split the box (Sec. 3.2). The bounds of $f$ too wide: split where they
   shrink most. Else: split where the difference is steepest.
5. **Use** $N$ with the disturbance $[-\varepsilon, \varepsilon] + W$ as the abstraction.

## Guarantee

$|f_j(z) - N_j(z)| \le \varepsilon_j$ on all of $Z$; then every run of the original system that
stays in $X$ is a run of the network system, and $T_N \preceq_{AS} T$ with the identity
relation (R-0098; the relation is ddma's elementary step, the source speaks of trajectories).
A controller found on the network system with its disturbance therefore works on the original
system. Computed in floating point with a relative margin of $10^{-12}$, not outward rounded.

**Example.** $f(x) = x^2$ on $[-1, 1]$ and $N(x) = |x|$ (a network with two neurons). The largest
error is $1/4$, at $x = \pm 1/2$. ddma certifies $\varepsilon = 0.2501$, and for $\varepsilon =
0.24$ it returns counterexamples near $\pm 1/2$.

**What it does not give.** When $f$ is known, the exact image of a box under $f$ lies inside
the image under $N$ enlarged by $\varepsilon$. A grid abstraction made from $f$ directly is
thus at least as precise as one made through the network, up to how tightly each image is
bounded, and the comparison below shows this. The network pays off when a later step needs a
piecewise affine system, or when evaluating $f$ is expensive.

## Complexity

Training: iterations times batch size times number of weights. Proof: number of boxes times
$O(L^2 h^3)$ for $L$ layers of $h$ neurons. The number of boxes depends on $\varepsilon$ and can
grow exponentially with the number of inputs; the source gives no bound.

## Comparison harness

- `ddma.neural_abstraction.map`: the two static maps, network plus error on each grid cell.
- `ddma.neural_abstraction.safety`: a network over $(x, u)$, then the grid and the input points
  of `ddma.jacobian_image.safety`.

Quick preset (network 32 x 32, 3000 iterations; safe-set fraction, larger is better):

| benchmark | network | same grid, $f$ directly (`ddma.jacobian_image.safety`) |
|---|---|---|
| `acc2d_l4dc` | 0 | 0.905 |
| `dc_motor_pola` | 0.982 | 0.982 |
| `lorenz_tac` | 0 | 0.560 |
| `lotka_volterra_2d` | 0.485 | 0.504 |
| `lotka_volterra_2d_euler` | 1 | 1 |
| `dc_motor_lavaei` | 1 | 1 |
| `jet_engine_lavaei` | 0 | 0.187 |
| `thermal_two_zone` | 0.995 | 1 |

Mean tightness $\mu$ of the two maps (smaller is better): `scalar_map_tac` 10.8 against 7.8,
`scalar_map_thesis` 4.5 against 3.5. The zeros come from the added error: 0.33 m on the distance
in `acc2d_l4dc`, 0.6 to 0.9 on the Lorenz states. No run of the closed-loop check left a
winning set.

## Reproduction (`reproductions/arxiv2025_mathiesen.py`)

**Table 1.** The authors' networks are stored in their repository as large files that could not
be downloaded here, so ddma trained its own 16 networks with the source's layers, activation,
loss, batch size (4,096) and iterations (50,000), up to the scaling below. All 16 networks are certified on
100 % of the domain at the source's $\varepsilon$ (App. A), as in the source, with one training
seed each. The proofs take 0.01 to 2.5 s (5 s in total; the source reports 0.02 to 94.5 s). The times do
not compare the two provers: ddma's networks are different ones, and most have errors well
below $\varepsilon$ (for example 0.0055 against 0.02 for `Sine2D`), which makes the proof
easier.

**Sec. 4.2 (trajectory predictor of the quadratic system, $\varepsilon = 0.1$).** The published
code trains an autoencoder with a linear map in between and, by default, no hidden layers;
the paper does not state the layers. Such a network has no activation function, so it is an
**affine** map of the initial state, while the exact trajectory contains $x_1(0)^2$. ddma
trained this network with the library the source uses (dlkoopman 1.2.1), its settings (App. B)
and trajectories from the exact solution:

| predictor | mean squared error (scaled) | largest error | certified | counterexamples |
|---|---|---|---|---|
| source | 0.002 | not printed | 99.03 % | 29 at 2 points near a corner |
| trained here, seed 0 | 0.0019 | 0.129 | 83.8 % (99.2 % from a 16 x 16 grid) | 33 at 2 points, both corners |
| trained here, seed 10 | 0.0020 | 0.129 | 91.2 % (98.9 % from a 16 x 16 grid) | 18 at 1 corner |
| least squares affine map (closed form) | 0.0017 | 0.0994 | 100 % | 0 |

The error, the size of the certified part and the place of the counterexamples agree with the
source; the exact figures depend on its network and on where boxes are split, since a box with
a counterexample is given up whole. The last row shows how close the case is: the affine map
with the least mean squared error stays just below $\varepsilon = 0.1$, and a slightly
worse one exceeds it in the corners.

Not yet reproduced (listed in `docs/REPRODUCTION.md`): the dReal columns of Table 1, the
exact figures of Sec. 4.2, and Sec. 4.3 (compression of a network with 4.2 million weights;
89 hours in the source).

## Known issues in the source

- "Any trajectory of $f$ is a trajectory of the abstraction" (after Def. 1) holds only while the
  trajectory stays in the region $X$ where the error is bounded.
- App. A does not print the domain, constants and units of the low-thrust spacecraft, nor its
  $\varepsilon$; ddma uses those of the authors' code ($\varepsilon = 0.01$).
- Prop. 1 assumes $f$ continuously differentiable, which the two non-Lipschitz examples (Apps.
  A.5, A.6) are not at $x_1 = 0$; Remark 1 covers them (any affine bounds do).
- Table 1 prints dimension 1 for `NonLipschitzVectorField1`, which has two states (App. A.5). The
  value of $\mu$ of the Van der Pol oscillator is not printed (1 in the code).
- App. B says the data are drawn anew at each iteration; the authors' code draws them every 50
  iterations.
- The authors' training code (`train_nn.py`) means to keep the best network and to lower the
  step size from $10^{-3}$ to $10^{-6}$ along a cosine (App. B). As written it does neither:
  the stored copy of the best weights shares memory with the weights being trained, so the
  last network is kept, and the scheduler receives the loss in place of the iteration number,
  so the step size stays at $10^{-3}$. Both were checked by running these calls in PyTorch. The
  certificates are not affected; ddma follows the paper's text.
- The published settings of Sec. 4.2 give an affine predictor (see Reproduction).

## Deviations from the source

- **Solver.** The source decides the conditions of Thm. 1 exactly with Marabou; ddma uses
  affine bounds of the network and splits more. Sound, but no box is certified that needs
  the exact answer.
- **Remainders** are the exact ranges for each elementary function, never wider than the
  source's Lagrange or end-point bounds.
- **Finding $\varepsilon$** (`epsilon=None`): the bound starts from the error met at the first
  points and grows with each larger error; ends with a proven bound at most 1.1 times the
  largest error met. The source fixes $\varepsilon$ and mentions a search for the best one
  without an algorithm (Remark 2).
- **Training** in scaled inputs and outputs, folded into the weights afterwards.
- **Per-output $\varepsilon_j$** (Remark 3) is supported; a bound that varies with the state
  (also Remark 3) is not.
