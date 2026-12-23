# Three shapes of neural abstractions: constant, affine, sigmoid (Edwards et al. 2023)

**Source:** `edwards2023tradeoff` (Edwards, Giacobbe and Abate, "On the Trade-Off Between Efficiency
and Precision of Neural Abstraction", QEST 2023), read in full with its appendices as arXiv:2307.15546
on 2026-12-23; the version of the proceedings could not be opened. The authors' code
(github.com/aleccedwards/qest-na, MPL-2.0) was read. Particle swarm: `kennedy1995particle`. Theory
register: [R-0112](../theory/R-0112.md) (pieces, sets over time), [R-0098](../theory/R-0098.md) (one
error for a whole network).
**Code:** {func}`~ddma.methods.neural_network.fit_step_network`, `fit_network(activation="sigmoid")`,
{func}`~ddma.methods.neural_regions.linear_regions`; recipes
{mod}`ddma.methods.neural_regions_recipe` and {mod}`ddma.methods.neural_abstraction_recipe`;
reproduction `reproductions/qest2023_edwards.py`; tests `tests/test_neural_templates.py`.

Catalogue entry #214 (wave 8). The affine shape and the error per piece are on the page of
{doc}`abate2022neural`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.neural_constant.map`, `ddma.neural_constant.safety`,
  `ddma.neural_sigmoid.map`, `ddma.neural_sigmoid.safety`).

## System class

$\dot x = f(x) + w$ on a box $X$, $f$ known and continuous, not necessarily Lipschitz, $w$ bounded, as
for {doc}`abate2022neural`. Update maps $x^+ = f(x, u)$ and inputs are ddma's extension.

## Method

The shape of the network decides the shape of the abstraction (Sec. 2.5):

| shape | last hidden layer | abstraction | training |
|---|---|---|---|
| constant (eq. (6)) | unit step, ReLU before it | polyhedral pieces with a constant speed each | particle swarm on the largest error (Sec. 3.1, eq. (9)) |
| affine | ReLU | polyhedral pieces with an affine field each | gradient steps |
| sigmoid (eq. (7)) | sigmoid | one smooth system | gradient steps |

A step has no useful gradient, hence the swarm. The errors are proven by splitting boxes: per piece for
the first two shapes, one for the sigmoid network.

## Guarantee

As for {doc}`abate2022neural`: every run of the original system is a run of the abstraction with its
disturbance as long as it stays in $X$. A piecewise constant network jumps between its pieces; the
proof uses each constant on its closed piece, so nothing is assumed about the value on a border.

**Example.** $f(x) = x$ on $[0, 1]$ with one step at $0.5$: the best constants are $0.25$ and $0.75$,
with error $0.25$. An affine or a sigmoid network does far better here with one neuron, since $f$ is
affine. Constant pieces need about $1/(2\varepsilon)$ pieces for the error $\varepsilon$.

## Complexity

Affine and constant pieces: up to $2^h$ pieces for $h$ neurons, with linear programs per piece. The
4-D network with 25 step neurons has 2645 pieces. The sigmoid shape has no pieces to list. Its
4-D proofs take about 0.1 s or less, against 1 to 15 s for affine pieces and more than a minute for
constant ones. The swarm costs iterations times particles times samples.

## Comparison harness

Quick preset. Safe-set fraction (larger is better) on the same grids; affine and direct columns from
{doc}`abate2022neural`:

| benchmark | constant, 12 neurons | affine, 8 neurons | sigmoid, 16 neurons | $f$ directly (`ddma.jacobian_image`) |
|---|---|---|---|---|
| `acc2d_l4dc` | 0 | 0 | 0 | 0.905 |
| `dc_motor_pola` | 0 | 0.982 | 0.982 | 0.982 |
| `lorenz_tac` | 0 | 0 | 0 | 0.560 |
| `lotka_volterra_2d` | 0 | 0.416 | 0.465 | 0.504 |
| `lotka_volterra_2d_euler` | 0 | 0.962 | 1 | 1 |
| `dc_motor_lavaei` | 1 | 1 | 1 | 1 |
| `jet_engine_lavaei` | 0 | 0 | 0 | 0.187 |
| `thermal_two_zone` | 0 | 0.990 | 0.990 | 1 |

Mean tightness $\mu$ of the two maps (smaller is better): `scalar_map_tac` 42.4 (constant), 13.3
(affine), 13.1 (sigmoid), 7.8 (directly); `scalar_map_thesis` 12.4, 5.8, 3.9, 3.5. Constant pieces are
of little use here: a grid already gives each cell its own box, and the error of the network comes on
top. A small sigmoid network is as good as or better than affine pieces, and quicker to prove.

## Reproduction (`reproductions/qest2023_edwards.py`)

**Table 1.** Ten networks of ddma per row, layers of the source. Errors are 1-norms over the outputs, mean
(smallest to largest). **The two error columns are not on one scale:** the source prints the largest sampled
error divided by 0.8 (authors' code; the paper does not say so), so its networks have at most 0.8 times the
printed error on its samples. "Best output layer" keeps the hidden layer the swarm found and computes the
output layer by linear programs, best on the training points. ddma's errors are proven, at most 2 % above the largest error met (10 %
in 4-D; in 6-D the source's rule, the largest sampled error divided by 0.8, then proven).

| system, layers | source: error; pieces | ddma: error; pieces | ddma, best output layer |
|---|---|---|---|
| Water tank, constant 15 | 0.22 (0.16 to 0.27); 5.3 | 0.20 (0.15 to 0.27); 8.4 | 0.19 (0.15 to 0.27) |
| Water tank, affine 12 | 0.09 (0.08 to 0.10); 7.0 | 0.08 (0.06 to 0.10); 7.1 | |
| Water tank, sigmoid 4 | 0.07; 1 | 0.10 (0.09 to 0.11); 1 | |
| Non-Lipschitz 1, constant 20 | 1.21 (0.97 to 1.47); 26.5 | 1.45 (1.00 to 1.98); 63.8 | 0.87 (0.74 to 1.00) |
| Non-Lipschitz 1, affine 10 | 0.12 (0.10 to 0.14); 14.0 | 0.09 (0.07 to 0.14); 18.9 | |
| Non-Lipschitz 1, sigmoid 4 | 0.08 (0.05 to 0.10); 1 | 0.10 (0.08 to 0.12); 1 | |
| Non-Lipschitz 2, constant 24 | 1.97 (1.58 to 2.25); 73.4 | 2.63 (1.91 to 3.26); 70.1 | 1.86 (1.42 to 2.60) |
| Non-Lipschitz 2, affine 12 x 10 | 0.12 (0.11 to 0.13); 23.8 | 0.09 (0.05 to 0.14); 42.0 | |
| Non-Lipschitz 2, sigmoid 10 | 0.08 (0.06 to 0.10); 1 | 0.14 (0.08 to 0.16); 1 | |
| Water tank 4-D, constant 25 | 2.57 (2.47 to 2.69); 1.5 | 4.72; 2645 (one network) | 1.90 |
| Water tank 4-D, affine 12 | 0.80; 8.1 | 0.14 (0.11 to 0.19); 84.4 | |
| Water tank 4-D, sigmoid 7 | 0.35; 1 | 0.14 (0.13 to 0.16); 1 | |
| Water tank 6-D, affine 16 | 1.30; 16.0 | 0.37 (0.31 to 0.44); 535 | |
| NODE1, constant 20 | 1.83 (1.59 to 2.12); 63.1 | 2.63 (1.87 to 3.56); 66.3 | 1.27 (1.01 to 1.44) |
| NODE1, affine 5 | 0.20; 5.8 | 0.03 (0.02 to 0.04); 5.6 | |
| NODE1, sigmoid 3 | 0.20; 1 | 0.03 (0.02 to 0.03); 1 | |

The order of the shapes is the source's: constant pieces are far less precise, affine and sigmoid are
close. The rows with one number in the source (0.07, 0.80, 0.35, 1.30, 0.20) are error targets at
which its training stops, not the best that the layers can do. With one swarm run the constant
networks are 20 to 45 % above the printed errors in 2-D, and 50 to 80 % without the division by 0.8. For
Non-Lipschitz 2 (2.63 against 2.50) and the 4-D tank (4.72 against 2.00) ddma's own networks as found by
the swarm are no better than one constant (next table). The source makes
four attempts at once and runs the swarm again from the best point after each failed proof. With
the best output layer the constant networks are below the printed means; without the division by 0.8
this holds for Non-Lipschitz 1, NODE1 and the 4-D tank only. The source's rows average its successful
runs (7 to 10 of 10 in the authors' data).

**Constant pieces on a plain grid** (not in the source; largest proven error, 1-norm). In 2-D a
grid without any network has about a third of the printed error or less, with no more pieces (less than
half without the division by 0.8). In 1-D the networks are better.

| system | one constant | grid: pieces, error | source's networks: pieces, error (means) |
|---|---|---|---|
| Water tank | 0.71 | 5, 0.32 | 5.3, 0.22 |
| Non-Lipschitz 1 | 1.50 | 24, 0.43 | 26.5, 1.21 |
| Non-Lipschitz 2 | 2.50 | 72, 0.67 | 73.4, 1.97 |
| Water tank 4-D | 2.00 | 16, 1.21 | 1.5, 2.57 |
| NODE1 | 2.98 | 63, 0.38 | 63.1, 1.83 |

**Table 3** (App. B, Non-Lipschitz 2): the error averaged over the pieces against one bound.

| shape | source: one bound, mean over pieces | ddma |
|---|---|---|
| constant, 20 | 1.89, 1.20 | 2.23, 1.12 (best output layer 1.61, 0.94) |
| affine, 14 x 12 | 0.14, 0.07 | 0.09, 0.04 |

**Sets reached within 1 time unit** (Fig. 3, Non-Lipschitz 2; box around all sets; the source's read off
the pictures):

| shape | source | ddma |
|---|---|---|
| constant network | $[-0.6, 0.45] \times [-0.8, 0.65]$ | all of $X$; best output layer $[-1, 1] \times [-0.55, 1]$ |
| constant, grid of 72 | | $[-0.56, 0.25] \times [-0.51, 0.49]$ |
| affine | $[-0.3, 0] \times [-0.5, 0.2]$ | $[-0.32, 0.01] \times [-0.50, 0.08]$ |
| sigmoid | $[-0.3, 0] \times [-0.5, 0.1]$ | $[-0.31, 0.01] \times [-0.50, 0.07]$ |
| $f$ without a network | | $[-0.27, 0.01] \times [-0.50, 0.00]$ |

Not reproduced (`docs/REPRODUCTION.md`): Table 2 (times), the runs of PHAVer, SpaceEx and Flow\*, the
success rates of Table 3, and the set of the constant network in Fig. 3.

## Known issues in the source

- **Water Tank 4D, constant shape:** the printed errors (2.47 to 2.69, with 1 to 4 pieces) are on average not better
  than one constant for the whole domain, whose error is 2.0; with the authors' division by 0.8 that would be
  2.5, hardly above their smallest value. The source says that the training does less well here (Sec. 5.1),
  not that nothing is gained.
- **The errors of Table 1 are at least 25 % above the sampled ones** in the authors' code (largest sampled
  error divided by 0.8, or a target that training must undercut by that factor, `cegis/nn.py`); the paper
  does not say so.
- **NODE1 ("a neural ODE")** is almost linear: it differs from $(-x_1 + x_2, -x_2)$ by less than 0.03
  (1-norm, sampled) on its domain. Two triangles with interpolated values give the proven error 0.026, against
  the printed 0.20 with 4 to 7 affine pieces. Its domain and first set are not in the paper; the
  authors' code has $[-1, 1]^2$ and $[0.5, 0.51]^2$.

## Deviations from the source

- **Safety and sets:** {func}`~ddma.methods.inclusion_tube.inclusion_tube` in place of PHAVer, SpaceEx and
  Flow\*; proofs by box splitting in place of dReal.
- **Training:** one swarm run, without new samples at counterexamples and without parallel attempts; samples
  from $X$ itself (the authors' code enlarges the box by 0.1 per side for some systems); inputs and
  outputs are scaled; the best output layer is ddma's addition [elementary].
- **Table 3:** means over all ten networks; the authors' data average their successful runs only.
- NODE1 is the authors' network, with weights read from the formula in their file `node1.model` (five
  decimals).

## Related later work

The papers that cite the source (OpenAlex, 2026-12-23: four; three abstracts read, one has none) use
piecewise affine networks for planning and control, or lower the error on a part of the domain
(`bakhori2026certified`). None gives another way to build constant or sigmoid abstractions.
