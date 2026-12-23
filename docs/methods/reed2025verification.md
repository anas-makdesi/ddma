# Verification through an autoencoder latent space (Reed et al. 2025)

**Source:** `reed2025verification` (Reed, Laurenti and Lahijanian, "Verification of Unknown Dynamical
Systems via Autoencoder Latent Space", arXiv:2512.13593), a preprint, read in full with its appendices in
version 5 on 2026-12-23. Built on: `amos2017input` (convex networks), `lew2022simple`
(sampled reachable sets), `reed2025error` (error of a Gaussian process), `skovbekk2025formal`
(abstractions from Gaussian processes). Theory register: [R-0120](../theory/R-0120.md).
**Code:** {mod}`ddma.methods.latent_abstraction`, {mod}`ddma.methods.latent_encoder`,
{mod}`ddma.numerics.gaussian_process`; examples {mod}`ddma.benchmarks.latent_examples`; comparison
recipe {mod}`ddma.methods.latent_abstraction_recipe`; reproduction `reproductions/arxiv2025_reed.py`;
tests `tests/test_latent_abstraction.py`.

Catalogue entry #253 (wave 8).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.latent_abstraction.safety`).

## System class

$x^+ = f(x)$ on a compact set $X$, $f$ continuous and unknown, known only from pairs $(x, x^+)$; no
inputs, no noise. ddma's main version needs $f$ (or bounds of its images) and allows a finite set of
inputs and a bounded disturbance.

## Method

1. **Train an encoder** $h : \mathbb{R}^{n_x} \to \mathbb{R}^{n_p}$, a network with convex outputs, with five
   loss terms (Secs. 4.1-4.2; {func}`~ddma.methods.latent_encoder.fit_encoder`).
2. **Divide the latent space into cells** and mark the cells of the goal and of the unsafe set (Sec. 4.3).
3. **Find the successors of a cell** $q$: the latent points of $f(x)$ for **all** $x$ with $h(x) \in q$
   (Def. 1). The source learns them with an *inclusion GP*, a Gaussian process with one more
   input $c$ that tells apart the states behind one latent point (Sec. 4.4;
   {func}`~ddma.methods.latent_abstraction.inclusion_transitions`). ddma's main version proves them with
   boxes that cover $X$ ({func}`~ddma.methods.latent_abstraction.latent_abstraction`).
4. **Decide reach-avoid** on the finite system: yes, no or undecided for each cell.

## Guarantee

If a cell is marked yes, every state that maps into it reaches the goal set and avoids the unsafe set
until then. This holds only when a goal cell contains latent points of goal states **only**. The source
states this condition (Lemma 2, App. C.2), but its case studies are described without it (App. B.7), see
below.

**Example.** $h(x) = x_1$ on $[-1, 1]^2$ and the goal $|x_1| \le 0.3$, $|x_2| \le 0.3$. The state $(0.1, 0.9)$
is not in the goal, but its latent point 0.1 lies in the image $[-0.3, 0.3]$ of the goal. A sound goal
region is empty here. For the goal $|x_1| \le 0.3$ with any $x_2$ it is $[-0.3, 0.3]$.

## Complexity

The latent grid grows with $n_p$ only. The proof of the transitions does not: the cover has the
dimension of the state, or of the few numbers that determine it. The source avoids the cover by sampling
and learning, and with it the proof.

## Comparison harness

Quick preset, safe-set fraction (larger is better), one latent coordinate for two states and two for
three:

| benchmark | latent space (this page) | same system on its own grid (`ddma.jacobian_image`) |
|---|---|---|
| `acc2d_l4dc` | 0 | 0.905 |
| `dc_motor_pola` | 1 | 0.982 |
| `dc_motor_lavaei` | 1 | 1 |
| `dcdc_boost` | 0 | 0 |
| `jet_engine_lavaei` | 0 | 0.187 |
| `lorenz_tac` | 0 | 0.560 |
| `lotka_volterra_2d` | 0.144 | 0.504 |
| `lotka_volterra_2d_euler` | 1 | 1 |
| `thermal_two_zone` | 1 | 1 |

Where the whole safe set can be kept, 20 latent cells are enough to show it. Elsewhere the hidden
coordinate costs more than the smaller grid saves. Results depend on the training: with 600 in place of
1500 iterations `thermal_two_zone` falls to 0.

## Reproduction (`reproductions/arxiv2025_reed.py`)

**Table 1, last column**: share of the latent volume from which the goal is proven to be reached. ddma's
own encoders (two layers of 32 or 64 neurons), known dynamics.

| example | source | ddma, goal region as in App. B.7 | ddma, sound goal region | grid of the states, no encoder |
|---|---|---|---|---|
| 3 states | 99.999 ± 0.002 % | 100 % | **0 %**; 85.9 % with ddma's training | 100 % |
| 6 states | 100 ± 0 % | 100 % | **0 %** | 100 % |
| 6 states, obstacle | 47.29 ± 11.25 % | 82.2 % | **0 %** | 95.0 % |
| 26 states | 48.15 ± 3.55 % | not run | 27.2 % | 91.2 % |

- The goal region of the third column is the box around the image of the goal set; the source uses the
  convex hull of samples. This changes the size of the region, not the shares here (checked with a tolerance of $10^{-9}$ at
  the faces).
- The statement "every run reaches the goal" is true for the first two rows, also by simulation. What
  fails is its proof through the latent space.
- With ddma's extra training terms one latent coordinate becomes small exactly near the goal set, and
  the sound version proves 85.9 % of the first example. This number changes with the training and
  the grid (between 52 % and 86 % in our trials).
- The last column uses the two or three numbers that determine the state: the 6 states are a function
  of 3 and the 26 of the position of the robot. On a grid of these ($44^3$, $46^3$ and $240^2$
  cells) the same proof gives more than every latent space tried. (Shares of $X$, not of the latent volume.) The examples therefore do not show a
  gain over known methods when the dynamics are known.
- 26 states: the room, the speed of the robot and the controller are ddma's, so the number is not
  comparable closely. 93.4 % of the simulated runs reach the goal.

**Table 2** (`--ablation`), loss terms switched off, 6 states, two seeds. As in the source, the latent
space keeps its size only with the distance term $L_5$ (standard deviation of about 0.6 in both
directions in tests 4, 6, 7, 9 and 10) and is far smaller in tests 3, 11 and 12. Not confirmed: the
collapse in test 5 (one of two seeds), test 8 and one seed each of tests 4 and 10, and the domains of size
1000 in test 1. Test 2 uses another loss that is not described fully and was not run.

**App. B.3**: the set $z^+ \in \{1.1 x\}$ with $x + y = z$, $|x|, |y| \le 1$. The inclusion GP gives
$[-1.1, 1.1]$ for every $z$, the exact set at $z = -1$ is $[-1.1, 0]$: the values of $c$ that do not belong
to $z$ are not excluded.

**From data**, a small example of ddma with 2 states and one latent coordinate: 40 transitions prove the
whole space if the norm bound is up to 5 times the smallest possible one, and 26.7 % at 20 times.

Not reproduced (`docs/REPRODUCTION.md`): the times of Table 1, the source's encoders, the learned
kernels, the inclusion GPs of the three case studies and the PPO controller; none is published.

## Known issues in the source

- **Goal region.** Lemma 2 and App. C.2 remove from the image of the goal set all latent points of other
  states. App. B.7, on the implementation, takes every cell inside the image. With a convex encoder that
  keeps $x_1$, as in the first example, a latent point stands for goal states only if it lies below all others
  at the same $x_1$ (R-0120, item 5). In Fig. 1(a), as drawn, the domain reaches far below the goal region, so
  the sound region would be empty and the printed 99.999 % cannot come from it (read off the figure, the
  network is not published). With ddma's encoder the state
  $(-0.117, 0.081, -1)$, far from the goal set $\|x\|_\infty \le 0.2$, counts as a goal state. For 6 and 26
  states only the wording of App. B.7 is known.
- **The radius after Prop. 3** (App. B.1) has the exponent $1/n_p$ where the source it cites needs $1/n_x$. For
  26 states, two latent coordinates and 200,000 samples it is 0.00025 and the needed one about 0.3.
- **Lemma 1** (connected sets behind a latent point) is false (R-0120, item 10). ddma does not use it.
- **The norm bound $B$** is said to follow from a Lipschitz constant by `skovbekk2025formal`, Prop. 2.
  That proposition is false (R-0120, item 9); its printed version in the journal was not compared.
- App. B.4 assumes that $h \circ f$ is within $10^{-10}$ of a function of finite norm. Such a function
  exists, but its norm is not known and enters the error bound.
- "No" cells: Sec. 4.4 says that no state in them satisfies the specification; App. B.7.2 reports that
  only 40 % of the runs from there collide. ddma's "no" is a proof (R-0120, item 4).
- Three regions mapped with confidence $1 - \delta$ each give $1 - 3 \delta$ together.

## Related work

`mootz2026latent`, the one citing paper that was found, studies the same danger for safety filters:
a state can be unsafe while its latent point reads safe. `wu2026points` evaluates a latent certificate over
a set of states around an estimate.
