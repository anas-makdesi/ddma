# Neural abstractions as piecewise affine systems (Abate et al. 2022)

**Source:** `abate2022neural` (Abate, Edwards and Giacobbe, "Neural Abstractions", NeurIPS 2022),
read in full with its appendices as arXiv:2301.11683 on 2026-12-22, and `edwards2023tradeoff` (Edwards,
Giacobbe and Abate, "On the Trade-Off Between Efficiency and Precision of Neural Abstraction", QEST
2023), read as arXiv:2307.15546, of which only the error per region (Sec. 3.3) is built. The
authors' code (github.com/aleccedwards/neural-abstractions-nips22, MPL-2.0) was read, and its six
published models were checked. Sets over time: `althoff2008reachability`. Theory register:
[R-0112](../theory/R-0112.md).
**Code:** {mod}`ddma.methods.neural_regions`, {mod}`ddma.methods.inclusion_tube`; comparison recipes
{mod}`ddma.methods.neural_regions_recipe`; reproduction `reproductions/neurips2022_abate.py`; tests
`tests/test_neural_regions.py`.

Catalogue entry #52 (wave 8), with part of #214.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.neural_regions.map`, `ddma.neural_regions.safety`).

## System class

$\dot x = f(x) + w$ on a box $X$, $f$ known and continuous, not necessarily Lipschitz, $w$ bounded
(Def. 1). ddma needs affine
bounds of $f$ on small boxes, as in {doc}`mathiesen2025certified`. Any box of
disturbances, update maps $x^+ = f(x, u)$ and inputs are ddma's extensions.

## Method

1. **Train** a ReLU network on samples of $f$
   ({func}`~ddma.methods.neural_network.fit_network`).
2. **Find its linear pieces** (Secs. 4.1-4.2, App. C): polyhedra on which the network is
   $A_i x + b_i$ ({func}`~ddma.methods.neural_regions.linear_regions`).
3. **Prove an error per piece** (2023 paper, eq. (11);
   {func}`~ddma.methods.neural_regions.certify_region_errors`).
4. **Check safety** (Cor. 1): enclose all states reachable from $X_0$ up to time $T$ and test them
   against the unsafe set ({func}`~ddma.methods.inclusion_tube.inclusion_tube`).

## Guarantee

Every run of the original system is a run of the piecewise affine system with disturbance as long as
it stays in $X$. If the computed sets miss the unsafe set, no run from $X_0$ meets it up to $T$ before
leaving $X$. "Not proven" is no counterexample.

**Example.** $f(x) = x^2$ on $[-1, 2]$ and $N(x) = |x|$. The two pieces are $-x$ on $[-1, 0]$ and $x$ on
$[0, 2]$. The error is at most $1/4$ on the first and 2 on the second (at $x = 2$). One bound for the
whole domain would be 2 everywhere.

## Complexity

The number of pieces grows with neurons and dimension (at most $2^h$ for $h$ neurons; about 30 for two
layers of 14 in the plane, 330 for 20 neurons in three dimensions). Each neuron costs one or two linear
programs per piece it may cut. The proof splits boxes, exponentially many in the dimension in the
worst case.

## Comparison harness

Quick preset. Safe-set fraction (larger is better), a network with 8 neurons and an error per piece,
against a network of 32 x 32 with one error, and against $f$ itself on the same grid:

| benchmark | pieces (this page) | one error (`ddma.neural_abstraction`) | $f$ directly (`ddma.jacobian_image`) |
|---|---|---|---|
| `acc2d_l4dc` | 0 | 0 | 0.905 |
| `dc_motor_pola` | 0.982 | 0.982 | 0.982 |
| `lorenz_tac` | 0 | 0 | 0.560 |
| `lotka_volterra_2d` | 0.416 | 0.485 | 0.504 |
| `lotka_volterra_2d_euler` | 0.962 | 1 | 1 |
| `dc_motor_lavaei` | 1 | 1 | 1 |
| `jet_engine_lavaei` | 0 | 0 | 0.187 |
| `thermal_two_zone` | 0.990 | 0.995 | 1 |

Mean tightness $\mu$ of the two maps (smaller is better), 32 neurons: `scalar_map_tac` 13.3 against
10.8 and 7.8, `scalar_map_thesis` 5.8 against 4.5 and 3.5. The networks here are smaller, because the
pieces have to be listed. The source's use, safety over a time horizon, has no benchmark in the
harness; see the last column of the next table.

## Reproduction (`reproductions/neurips2022_abate.py`)

**Table 1.** Six systems, safe up to time $T$. The own networks have the source's layers.

| system | source: pieces, safe | own network: pieces, errors, safe | published model: errors as printed, safe | $f$ without network |
|---|---|---|---|---|
| Jet engine | 8, yes | 30, (0.023, 0.022), yes | (0.039, 0.015), yes | yes |
| Steam governor | 29, yes | 58, (0.008, 0.063, 0.054), yes | wrong in three pieces | yes |
| Exponential | 12, yes | 31, (0.031, 0.007), yes | (0.113, 0.005), **reaches the unsafe set** | yes |
| Water tank (domain $[0, 2]$ from the authors' code) | 6, yes | 7, 0.045, yes | 0.097, yes | yes |
| Non-Lipschitz 1 | 12, yes | 20, (0.010, 0.044), yes | (0.012, 0.093), yes | yes |
| Non-Lipschitz 2 | 32, yes | 11, (0.066, 0.070), yes | (0.036, 0.081), yes | yes |

The published models have exactly the numbers of pieces of Table 1. With $f$ itself in place of the
network the same algorithm proves all six systems safe with its largest step (0.02), so on these
examples the network is not needed for the proof, also where $f$ is not Lipschitz.

**Table 2** (largest error, 2-norm). Networks, 10 seeds each, mean over the seeds that reach 0.5:

| system, layers | source: pieces, mean, success | ddma: pieces, mean, success |
|---|---|---|
| Jet engine, 10 | 9, 0.11, 1.0 | 13, 0.11, 1.0 |
| Jet engine, 10 x 10 | 27, 0.077, 1.0 | 23, 0.059, 1.0 |
| Jet engine, 15 x 15 | 61, 0.058, 1.0 | 83, 0.032, 1.0 |
| Steam governor, 10 | 27, 0.27, 1.0 | 57, 0.19, 1.0 |
| Steam governor, 20 | 236, 0.18, 1.0 | 329, 0.098, 1.0 |
| Exponential, 10 | 9, 0.29, 0.5 | 14, 0.21, 0.9 |
| Exponential, 20 | 30, 0.19, 0.9 | 52, 0.15, 1.0 |
| Exponential, 20 x 20 | 75, 0.15, 1.0 | 120, 0.046, 1.0 |

Interpolation on a simplicial mesh. The source prints the value of a general formula; ddma also
proves the error of the mesh itself:

| system, cells per axis | source: pieces, formula | ddma: pieces, formula | ddma: proven error |
|---|---|---|---|
| Jet engine, 2 / 4 / 8 | 8 / 32 / 128, 1.33 / 0.33 / 0.083 | the same | 0.62 / 0.18 / 0.048 |
| Steam governor, 2 / 4 | 24 / 192, 3.58 / 0.89 | **48 / 384**, 3.58 / 0.89 | 0.23 / 0.097 |
| Exponential, 2 / 4 / 8 | 8 / 32 / 128, 13.7 / 3.44 / 0.86 | the same pieces, **134 / 33.6 / 8.4** | 2.15 / 1.81 / 0.95 |

With proven errors on both sides the networks still win clearly on the exponential system and on the
jet engine. On the steam governor they are about equal to the mesh (57 pieces and 0.19 against 48 and
0.23; 329 and 0.098 against 384 and 0.097).

Not reproduced (`docs/REPRODUCTION.md`): the runs of SpaceEx and Flow\*, the dReal proofs, all times
(also Table 3).

## Known issues in the source

- **The published exponential model does not support "safe" in Table 1.** With the printed errors
  (0.113, 0.005), the run from $(0.45, 0.91)$ with constant disturbance $(-0.113, 0)$ is at $(0.395,
  0.505)$ at $t = 0.89$, inside the unsafe set $[0.3, 0.4] \times [0.5, 0.6]$, and $T = 1$. The original
  system is safe. A likely reason, not checked with SpaceEx: the published settings have
  `time-horizon` 0.5, and the run stays 0.68 time units in one piece, longer than that if
  the setting limits the time per piece. The other five settings have at least $T$.
- **The published steam governor model has three wrong pieces.** In pieces 3, 20 and 28 the printed error
  bounds fail on about 90 %, 90 % and 30 % of the piece (up to 1.26 against 0.105), and 7.2 % of $X$ lies
  in no piece. Runs of the true system stay in piece 22, whose bounds hold on samples, until $x_3$ is about
  0.998; just before they leave $X$ they cross a thin strip that belongs to no piece.
- **Table 2, exponential system, mesh columns** belong to another function. The authors' code
  (`benchmarks.py`) falls back to $(\sin e^{y+1}, e^{\sin(x+1)})$ when it differentiates symbolically;
  that function gives the printed 13.7, 3.44 and 0.86. For the system of App. A, eq. (16), the formula gives
  ten times as much when every term is bounded on its own, as that code does.
- **Table 2, steam governor, mesh columns** count 3 simplices per cube. A cube without new vertices
  needs at least 5; the usual subdivision has 6.
- The formula errors are far above the true ones (3.58 against 0.23), so Table 2 overstates the
  advantage of networks over meshes.
- Cor. 1 speaks about runs that stay in $X$. All runs of the steam governor from $X_0$ leave $X$ before
  $T = 2$ (between $t = 0.98$ and $1.54$ in simulation).

## Deviations from the source

- **Safety check:** sets of the differential inclusion in place of a hybrid automaton and SpaceEx.
  {func}`~ddma.methods.neural_regions.write_spaceex` writes the automaton in the authors' layout for a
  later run with SpaceEx; ddma has not run it.
- **Proof of the error:** box splitting with affine bounds in place of dReal.
- **Training:** samples drawn anew, no retraining on counterexamples (the source's loop,
  Sec. 3, Fig. 2). The error bound is found by the proof instead of being given.
- **Not built** from the 2023 paper: piecewise constant and sigmoid networks.

## Related later work

`bakhori2026certified` lowers the proven error of a trained network on a chosen part of the domain
without changing it elsewhere; not built here.
