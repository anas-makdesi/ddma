# Benchmark suite

`ddma.benchmarks` collects systems from the literature in one form, so that methods can be
compared on the same problems (roadmap items M0.3, M0.5, M0.6). Each entry is a
{class}`~ddma.benchmarks.Benchmark` record: the system, its sets, the noise, the
specification, structural tags, the source down to the equation, the experiment of the
source and the numbers it reports. Entries that have a paper reproduction in
`reproductions/` are tested against it; the others are tested against the numbers and
matrices printed in the source. Every entry has a MATLAB twin with the same values. To run methods against each
other on the entries, see {doc}`comparison`.

```python
from ddma import benchmarks

benchmarks.ids()  # all entries
benchmarks.ids(tag="monotone")  # a subset
b = benchmarks.get("lorenz_tac")
b.system  # a ddma.core.DiscreteTimeSystem (since roadmap M1.5)
b.system.step(x, u, w)  # one step (or a batch of rows)
b.system.simulate(x0, U, W)  # a trajectory
b.sets["X"] is b.system.state_space  # True: the sets X and U are the system's
b.noise.process  # the disturbance set W, a view of b.system.disturbance
X, U, Xnext = b.sample_data(rng, 10_000)  # uniform data (the source's law, where it gives one)
data = b.sample_transitions(rng, 10_000)  # the same draw as a ddma.TransitionData (M1.4)
b.source.key, b.source.location  # 'makdesi2024datadriven', 'Section V-C, eq. (40)'
```

```matlab
b = ddma.benchmarks.entry('lorenz_tac');
xn = b.system.step(X, U, W);
xs = ddma.benchmarks.simulate(b, x0, U, W);
```

```{note}
Since roadmap item M1.5 the records hold the core classes: `ddma.benchmarks.Box` and
`FiniteSet` are the core sets `ddma.core.Box` and `ddma.core.FiniteSet`, and
`ddma.benchmarks.System(dynamics, time, n_x, n_u, n_w, ...)` is a deprecated factory that
returns a `DiscreteTimeSystem`, `ContinuousTimeSystem` or `SetValuedMap` (with a
`DeprecationWarning`; kept for one minor release). In MATLAB,
`ddma.benchmarks.box` is `ddma.box` and `ddma.benchmarks.make_system` warns and returns the
core struct.
```

## Entries

| ID | catalogue | system | noise | specification | source |
|---|---|---|---|---|---|
| `acc2d_l4dc` | A1 | cruise control, leader at constant speed, $n_x = 2$, $n_u = 1$ | none | safety | L4DC 2021, Sec. 5.1, eq. (4) |
| `acc3d_adhs` | A2 | cruise control, $n_x = 3$, $n_u = 1$, coordinates $(d, v_1, -v_2)$ | $w \in [-0.1, 0.1]^3$, additive | assume-guarantee (8) | ADHS 2021, Sec. 5, eq. (7) |
| `acc3d_tac` | A3 | cruise control with known part $g$ and unknown monotone part | $w \in [-2, 2]$, through $T_0$ | assume-guarantee (39) | TAC 2024, Sec. V-B, eq. (38) |
| `vehicle_ct_saoud` | A4 | vehicle following, continuous time ($\tau = 0.5$), $n_x = 2$ | leader velocity $d \in [5, 15]$ (the text has $[0, 15]$, the source's code $d = 5$) | safety (lower closed) | complete abstractions, Sec. VI, eq. (30) |
| `vehicle3d_ct_saoud` | A4 | as above with the leader velocity as a state, $n_x = 3$ | leader force | safety (lower closed) | complete abstractions, Sec. VI, eq. (31) |
| `acc_force_ifac` | A5 | cruise control with force inputs, Euler $\tau = 0.8$, coordinates $(-v_l, -d, v_f)$ | leader force $w \in [-0.3 mg, 0.2 mg]$ | safety (lower closed) | IFAC 2026, Sec. 6, eqs. (14)–(17) (published result not certified for this range, see below) |
| `lorenz_tac` | A6 | controlled Lorenz system, Euler step $T_0 = 0.01$ | $w \in [-0.5, 0.5]^3$, through $T_0$ | maximal controlled invariant in $X$ | TAC 2024, Sec. V-C, eq. (40) |
| `scalar_map_tac` | A7 | static monotone map on $[-\pi, \pi]^2$ | $w \in [-0.1, 0.1]$ | none (fitting) | TAC 2024, Sec. V-A, eq. (37) |
| `scalar_map_thesis` | A7 | static map with bounded derivatives on $[-\pi, \pi]^2$ | $w \in [-0.1, 0.1]$ | none (fitting) | thesis, Sec. 3.4, eq. (3.36) |
| `lotka_volterra_2d` | A8 | competitive Lotka-Volterra as printed, $n_x = n_u = 2$ | none | controlled invariant in $X$ | embeddings paper, Sec. 7.1 |
| `lotka_volterra_2d_euler` | A8 | the same as the code ran it: Euler step $\Delta t = 0.1$ | none | controlled invariant in $X$ | embeddings paper, Sec. 7.1; `reproductions/ifac_embeddings_lv.py` |
| `nonlinear_chain_10d` | A9 | ring of ten coupled nonlinear units as printed, $u \in [-0.1, 0.1]^{10}$ | none | controlled invariant in $X$ | embeddings paper, Sec. 7.2 |
| `nonlinear_chain_10d_open` | A9 | the same as the code ran it: an open chain ($x_0 = x_{N+1} = 0$) | none | controlled invariant in $X$ | embeddings paper, Sec. 7.2; author's script |
| `thermal_two_zone` | A10 | linear two-zone thermal cell, not monotone | $w \in [-0.4, 0.4]^2$ | safety in $[-1, 1]^2$ | `makdesi_hierarchical`, eqs. (1), (25) |
| `random_linear_lahijanian` | P1 | planar linear system, random | Gaussian noise cut off to $[-0.4, 0.4]^2$ | $P_{<0.05}$ of an obstacle in one step (and two more) | Lahijanian et al. 2015, Sec. VIII-A |
| `random_switched_lahijanian` | P1 | planar linear system with three modes to choose from, random | uniform on $[-0.4, 0.4]^2$ | reach a destination past the obstacles, $P_{\ge 0.9}$ | Lahijanian et al. 2015, Sec. VIII-B |
| `bistable_switch_dutreix` | P2 | nonlinear monotone switch on $[0, 4]^2$, random, the state stays on the boundary | Gaussian noise cut off to $[-0.4, -0.2]^2$ | probabilistic LTL | Dutreix and Coogan 2021, eq. (17); with nine inputs and other goals (`controlled`, `controlled_goal`) Majumdar et al. 2024, Sec. 6 |
| `gene_regulation_soudjani` | P3 | gene regulation, $n_x = 3$, random; sampling interval not printed (1 s, from the numbers of Sec. 6.2.2) | Gaussian, grows with the state | probability of staying within 10 % of the steady state for 10 steps | Soudjani and Abate 2013, eq. (6.2) |
| `office_building_haesaert` | P4 | office air temperature, linear, $n_x = 5$, random, unlimited input; four smaller models in `setup` | Gaussian | stay within 0.5 degrees for 6 steps with the largest probability | Haesaert et al. 2017, Sec. 5.3 |
| `two_zone_heating_haesaert` | P5 | two heated zones and the outside temperature, linear, random, unlimited inputs | Gaussian | reach $[20.5, 21]^2$ and stay | Haesaert et al. 2017, eq. (2) |
| `jump_linear_julius` | P6 | linear, continuous time, $n_x = 6$, two outputs, no input, random | Brownian noise and jumps proportional to the state | largest output gap to three simpler systems | Julius and Pappas 2009, Sec. V-A, eq. (48) |
| `chain_automaton_julius` | P7 | oscillator that switches at random between 21 frequencies, continuous time, written as one linear system with $n_x = 42$; other frequency steps with `ddma.benchmarks.jump_linear.chain_automaton` | Brownian noise proportional to the state, random switches | largest output gap to one oscillator | Julius and Pappas 2009, Sec. V-B |
| `pendulum_zamani` | P8 | pendulum (angle, angular velocity), continuous time ($\tau = 3$), random, $U = [-1.5, 1.5]$ | Brownian, 0.03 times the state | visit $W_1$, then $W_2$, then stay in $W_1$ | Zamani et al. 2014, eq. (VI.1) |
| `dc_motor_zamani` | P9 | DC motor (speed, current), linear, continuous time ($\tau = 0.01$), random, $U = [-0.5, 0.5]$ | Brownian, 0.15 times the state | reach $[4.5, 5] \times [-0.25, 0.25]$ and stay, current within $\pm 0.25$ | Zamani et al. 2014, eq. (VI.2) |
| `random_switched_jackson` | P10 | planar nonlinear system with four modes to choose from, random | Gaussian, standard deviation 0.2 (printed as covariance $0.2 I$, see the notes) | visit D1 and D2, avoid O, on a finite run | Jackson et al. 2021, Sec. 6.3; sets from Adams et al. 2022, Fig. 4(a) |
| `car_parking_1d` | P11 | position of a car, linear, $n_x = 1$, random, $U = [-1, 1]$ | Gaussian | reach $[4.75, 6.25]$ without entering $[6.25, 10]$ before, 40 steps | van Huijgevoort and Haesaert 2022, Sec. 6, eq. (7) |
| `car_parking_2d` | P12 | the same in the plane, $n_x = 2$, $U = [-1, 1]^2$ | Gaussian | reach $[4, 10] \times [-4, 0]$ without entering $[4, 10] \times [0, 4]$ before, 40 steps | van Huijgevoort and Haesaert 2022, Sec. 6, eq. (7) |
| `gmdp_network_lavaei` | P19 | ring of four nonlinear parts with 3 states each, $n_x = 12$, random, inputs not limited | Gaussian, one noise per part | none; bound the output error of a finite model over 10 steps | Lavaei, Soudjani and Zamani 2021, Sec. 6, eq. (6.1) |
| `gmdp_network_lavaei_linear` | P20 | ring of four linear parts with 5 states each, $n_x = 20$, random, inputs not limited | Gaussian, one noise per part | none; bound the output error of a finite model over 5 steps | Lavaei, Soudjani and Zamani 2021, Sec. 6.1 |
| `unicycle_mpc_safe` | A11 | unicycle, continuous time, inputs $(v, \delta)$ | $w \in [-0.05, 0.05]^3$ | reach-avoid (sets in figure only) | EJC 2023, Sec. 5, eq. (13) |
| `unicycle_mpc_online` | A11 | unicycle, Euler $dT = 0.2$ | $d \in [-0.05, 0.05]^3$ | sequenced visits (sets in figure only) | ADHS 2024, Sec. 5, eq. (17) |
| `reactor_cascade_1` | C13 | stirred tank in which A and B react to a product and a side product, 5 states, 3 inputs, continuous time ($\tau = 1$ h); with 3 and 5 tanks from `reactor_cascade.cascade(n)` | reaction speeds and heats known to 30 % | safety: 20 to 80 degrees, side product at most 0.12 | Heinlein, Subramanian, Lucia 2025, Sec. V (numbers from the authors' script) |
| `road_girard` | C246 | five road sections with traffic lights at two entrances, three modes, continuous time ($\tau = 10$ s, inferred) | none | safety: at most 32 vehicles per section | Girard, Gössler 2020, Sec. 5 |
| `dcdc_boost` | C1 | switched boost converter, two modes, continuous time ($\tau = 0.5$) | none | safety in $[1.3, 1.7] \times [5.7, 5.8]$ | Girard, Pola, Tabuada 2010, Sec. 5.1 |
| `dc_motor_pola` | C3 | DC motor (current, speed), linear, continuous time, sampled exactly at $\tau = 5$ | load torque $v \in [-0.02, 0.02]$ | safety in $[0, 0.6] \times [0.05, 0.6]$ (ddma's variant: the source's one-period target $x_2(5) \ge 0.1$ has no solution) | Pola, Tabuada 2009, Sec. 6, eq. (6.1) |
| `pendulum_janssens` | C4 | frictionless pendulum $(\theta, \omega)$, $l = 1$ (authors' script), continuous time, steps of $\tau = 0.05$, $X = [-\pi, 2\pi] \times [-6, 6]$, $U = [-6, 6]$ | none | reach $[\pi \mp 17.5°] \times [-1, 1]$ from $I_1 = [\mp 5°] \times [-0.5, 0.5]$ (centre and corners) | Janssens, Banse, Calbert, Jungers 2025, Sec. IV-A; `reproductions/cdc2025_janssens.py --pendulum` |
| `dc_motor_lavaei` | C5 | DC motor (current, speed), linear, discrete time ($\tau = 0.01$), nearly dead-beat, $U = [-0.3, 0.3]^2$ | none | safety in $[-0.5, 0.5]^2$ (invariant under $u = 0$) | Lavaei, Frazzoli 2023, Sec. 6; `reproductions/lcss2023_lavaei.py` |
| `jet_engine_lavaei` | C6 | jet engine compressor, polynomial, discrete time ($\tau = 0.01$), $U = [-0.5, 0.5]$ | none | safety in $[-0.5, 0.5]^2$ | Lavaei, Frazzoli 2023, Sec. 6, eq. (6.1); `reproductions/lcss2023_lavaei.py` |
| `marine_vessel` | C7 | marine vessel (position, heading), continuous time, sampled exactly at $\tau = 5$ s, $X = [0, 10] \times [0, 6.5] \times [-\pi, \pi]$, $U = [0, 0.18] \times [-0.05, 0.05] \times [-0.1, 0.1]$ | none | reach $[7, 10] \times [0, 6.5] \times [\pi/3, 2\pi/3]$, avoid two boxes, from the two start states of the source's Fig. 2 | Devonport, Saoud, Arcak 2021, Sec. IV (dynamics as Meyer, Devonport, Arcak 2021, eq. (10.4)); `reproductions/cdc2021_devonport.py` |
| `mountain_car` | C8 | mountain car (position, velocity), discrete time, input held for 50 steps, $X = [-1.2, 0.6] \times [-0.07, 0.07]$, $U = [-1, 1]$ | none | reach $p \ge 0.5$ | Coppola, Peruffo, Mazo 2026, Sec. 6 (dynamics of Gymnasium's MountainCar-v0); `reproductions/automatica2026_coppola.py` |
| `polynomial_samari` | C9 | double integrator with $x_1^2$ in the second equation, polynomial, discrete time ($\tau = 0.2$), $U = [-2.5, 2.5]$ | none | safety in $[-0.5, 0.5]^2$ | Samari, Zaker, Lavaei 2025, Sec. 4 (system: Guo, De Persis, Tesi 2020); `reproductions/l4dc2025_samari.py` |
| `polynomial_samari_reach` | C9 | the same on $X = [-1, 1]^2$ (read off a figure) | none | reach $[0.7, 1]^2$ from $[-1, -0.6] \times [-1, -0.5]$, avoid $[-0.5, 0.5] \times [-1, 0.5]$ | as above, Fig. 2 |
| `nonlinear_ring_samari` | C10 | ring of ten scalar agents, not affine in the input, nonlinear couplings, discrete time, $u \in [-2, 2]^{10}$ | none | safety in $[-0.25, 0.25]^{10}$ | Samari, Nejati, Lavaei 2026, Sec. VII-C (more than 1000 agents there); `reproductions/tac2026_samari.py` |
| `double_integrators_ghasemi` | C11 | two coupled double integrators, linear, discrete time, declared as two parts, $U = [-5, 5]^2$ | $w \in [-0.1, 0.1]^4$ | safety in $[-5, 5]^4$ | Ghasemi, Sadraddini, Belta 2024, Sec. 7, Case Study 3 (two parts instead of random ones, ddma's choice); `reproductions/hscc2020_ghasemi.py` |
| `sirs_epidemic` | C12 | epidemic with susceptible, infected and immune people (SIRS), $(S, I)$, continuous time, infection rate $u \in \{0.26, 0.22, 0.17\}$ per day; steps of 1 day (ddma's choice, the source has no clock) | none | reach $S \ge 0.6$, $I \le 0.05$ keeping $S \ge 0.45$, $I \le 0.1$, from the five starts of the source's Figs. 4 and 5 | Ding, Hashimoto, Takai 2023, Sec. 4; `reproductions/arxiv2023_ding.py` |
| `vehicle_patrol_reissig` | C2 | vehicle (bicycle model) in a maze of 15 box obstacles, continuous time ($\tau = 0.3$), $x_3$ periodic, $X = \mathbb{R}^3$ | none | patrol two regions avoiding the obstacles (LTL) | Reissig, Weber, Rungger 2017, Sec. IX-A, eq. (28); `reproductions/tac2017_reissig.py` |
| `vehicle_reach_ajeleye` | C2 | the same vehicle and maze, $\tau = 0.25$ | $w \in [-\bar\lambda, \bar\lambda]$, $\bar\lambda = (0.15, 0.15, 0.015)$ | reach-avoid | Ajeleye, Lavaei, Zamani 2023, Sec. IV, eq. (17) |
| `vehicle_reach_kazemi` | C2 | the same vehicle and maze ($\tau = 0.3$ assumed) | $w_1 \in [-0.01, 0.01]$ on $\dot x_1$ | reach-avoid | Kazemi et al. 2024, Sec. VI-B, eq. (20) |
| `vehicle_reach_course` | C2 | the same vehicle ($\tau = 0.3$) on a small course made by ddma (**not from a paper**): $X = [0, 3]^2 \times [-2, 2]$, one obstacle $[1.2, 1.8] \times [0, 1.8]$ | $w_1 \in [-0.01, 0.01]$ on $\dot x_1$ (as Kazemi et al.) | reach $[2.2, 2.8] \times [0.2, 0.8]$ from $(0.5, 0.5, 0)$ | vehicle of Reissig, Weber, Rungger 2017, Sec. IX-A; course by ddma, for head-to-head runs of the growth-bound methods |
| `building_bds01`, `building_bdu01` | ARCH-BLD | building model (SLICOT), continuous time, $n_x = 48$, $n_u = n_y = 1$, sampled exactly at $\tau = 0.01$ | input $u \in [0.8, 1]$ (not chosen: verification) | output safety on $[0, 20]$ s: $y_1 \le 5.1 \cdot 10^{-3}$ (BDS01, safe) / $\le 4 \cdot 10^{-3}$ (BDU01, unsafe) | ARCH-COMP18 linear report (BLDF01); model and sets: Tran, Nguyen, Johnson 2016, Tables 2.1-2.2 |
| `iss_iss01`, `iss_isu01` | ARCH-ISS | International Space Station component 1r (SLICOT), $n_x = 270$, $n_u = n_y = 3$, sampled exactly at $\tau = 0.01$ | inputs in $[0, 0.1] \times [0.8, 1] \times [0.9, 1]$ (verification) | output safety on $[0, 20]$ s: $|y_3| \le 7 \cdot 10^{-4}$ (ISS01, safe) / $\le 5 \cdot 10^{-4}$ (ISU01, unsafe) | ARCH-COMP18 linear report (ISSF01); as above |

Continuous-time entries (`ddma.core.is_continuous_time(b)`) are `ContinuousTimeSystem`
records: `b.system.rhs(x, u, w)` is the vector field, and `b.setup["tau"]` the sampling
period the source used (when it gives one). They do not draw data (`sample_data` raises): the
source does not always say how it discretised. `b.system.discretize(tau)` gives a numerical
sampled model for simulation and data, which is not part of the source's experiment.

Initial sets: `b.sets["X0"]` is the system's initial set (`b.system.initial`; static maps
have none). It is the source's initial set where the source states one, and then
`b.setup["X0_source"]` says where; elsewhere it is $X$, the default of the core `System`
(a ddma convention). Of the current entries `polynomial_samari_reach` has one (the start set
of its reach problem) and `unicycle_mpc_safe`: the start
position $(0.3, 0.3)$ with the heading free in $[-\pi/2, \pi/2]$. The set $S_0$ of the
thermal example is a certified result (its area is in `reported`), not a given initial set.

Printed model and model run: where the source's code ran another model than the one printed
(confirmed by the author), both are entries, so methods can be compared on either: the
printed one keeps the paper's equation, and the one that was run carries the reported
numbers (`lotka_volterra_2d` / `lotka_volterra_2d_euler`, `nonlinear_chain_10d` /
`nonlinear_chain_10d_open`).

Deviations from the printed sources are recorded in each entry's `notes`:

- `acc_force_ifac` (erratum of the published result, found by the author): Secs. 6 and 6.1
  of the IFAC 2026 paper take the leader force in $[F_{min}, F_{max}]$ as the disturbance
  (writing $[W_l, W_u] = [F_{min}, F_{max}]$ with the $W$ of eq. (1)), and Secs. 6 and 7
  present the 61 skyline points of Fig. 1 as a robust safe region. The method's disturbance
  is additive and in state units (eq. (1); see also (3), (5), (12)). The run behind Fig. 1
  drew one leader force per data point and used the placeholder $W = [-0.01, 0.01]$ in every
  state coordinate (`setup["published_run"]`), while hard braking moves $z = -v_l$ by about
  2.38 to 2.61 m/s per step. The certificate is valid only if the data come from one
  monotone map with additive noise in $[-0.01, 0.01]$; the varying leader force breaks that,
  so nothing is certified for the stated leader-force range. Under hard braking no Prop. 3
  certificate ($T \in X$, $f(T, u) + W_u \preceq T$, eq. (12)) holds when a car moves at
  its corner: $z$ grows if $v_l > 0$, otherwise $h$ grows if $v_f > 0$, for every input
  (an elementary argument made in ddma, not taken from a source). This is about single
  lower sets; it does not say that no robust safe region with moving cars exists. The
  entry keeps $w \in [F_{min}, F_{max}]$ as the disturbance. Tests:
  `test_acc_force_ifac_hard_braking_breaks_every_moving_corner` and
  `test_acc_force_ifac_published_setup_is_not_robust` in `tests/test_benchmarks.py`.
- `lorenz_tac`: eq. (40) of TAC 2024 prints the first line as $\sigma(x - y + w_1) T_0$.
  The Jacobian bounds printed in the same section and the true disturbance bound
  $w T_0 = 0.005$ fit $x + (\sigma(y - x) + w_1) T_0$, the standard Lorenz form, which the
  entry and `reproductions/tac_lorenz.py` use.
- `lotka_volterra_2d`: the printed equation omits the self-competition terms
  $a_{11} = a_{22} = 1.2$ that the paper lists. Only with them does the printed derivative
  bound $\partial f_i / \partial x_i \in [-1.9, 0.7]$ hold (and is tight) on $X$; the entry
  uses them. The paper's code ran an Euler step $\Delta t = 0.1$ of these equations
  (confirmed by the author): that is `lotka_volterra_2d_euler`, whose derivative bounds are
  the exact ranges for $\Delta t = 0.1$ and which carries the reported 279 pairs. The
  printed model is the case $\Delta t = 1$, on which the method certifies nothing.
- `nonlinear_chain_10d`: the paper says the indices are taken modulo $N$ (a ring) and gives
  no input set. The author's script uses $u \in [-0.1, 0.1]^{10}$ (both entries use it) and
  an open chain with $x_0 = x_{N+1} = 0$ (`nonlinear_chain_10d_open`, which carries the
  reported time).
- `vehicle_patrol_reissig`, `vehicle_reach_ajeleye`, `vehicle_reach_kazemi` (catalogue C2,
  the vehicle maze): the three papers draw the 15 obstacles but print no coordinates; the
  entries take them from the SCOTS vehicle example (`rungger2015scotsvehicle`), checked by
  eye against Fig. 6 of Reissig et al., Fig. 2 of Ajeleye et al. and Figs. 3-4 of Kazemi et
  al. The obstacles are a `ddma.core.UnionSet` of boxes, unbounded in the angle. Reissig et
  al. take $X = \mathbb{R}^3$ with the angle periodic (`setup["periodic"]`); `X_data` is the
  box their compact cells cover. `reproductions/tac2017_reissig.py` recounts their
  abstraction with their convention (cells are closed, so cells that only share a face with
  a successor box or an obstacle meet it: Def. VIII.3, eq. (24), and Fig. 6): 38 879 942
  transitions against the printed 37 266 181 (+4.3 %) with the growth bound $L(u)$, and
  41 670 917 against 43 288 873 ($-3.7$ %) with $\sup_u L(u)$. The gaps are not explained
  (candidates: how the source integrated the flow from the cell centres, rounding at grid
  faces); the script also prints the counts under the other conventions.
- `vehicle3d_ct_saoud`: eq. (31) prints $\beta(u, v_2)$ and $\gamma(d, v_1)$, a swap: the
  text right after it makes $v_1$ the follower (with $\beta$ of (29)) and $v_2$ the leader,
  and defines $\gamma$ on $v_2$. The entry uses $\beta(u, v_1)$ and $\gamma(d, v_2)$.
- `vehicle_ct_saoud`, `vehicle3d_ct_saoud`: Table I, taken from Saoud, Girard, Fribourg
  2021, lists $d_1 = 10$ m, which the paper does not use: its specification is $h > 0$, and
  its $d_1$ is the lower bound of the disturbance set $D = [d_1, d_2]$ (here $[0, v_{max}]$
  or $[U_{min}, U_{max}]$). The state set $[0, 70] \times [0, 15]$ comes from $d' = 70$ m and
  $v_{max} = 15$ m/s (Table I), the grids and the extended volume $70.5 \times 15.5$.
- `vehicle_ct_saoud`: the text takes the leader velocity $d \in [0, v_{max}]$ as the
  disturbance, but the author's code behind Sec. VI fixes $d = 5$ m/s (MATLAB with
  $\tau = 0.9$ s, Python with $\tau = 0.5$ s, RK4), and both count leaving through
  $h = 70$ m as safe. With the printed range the leader may stop, and no cell-based
  abstraction certifies any state. The entry takes $d \in [5, 15]$ m/s and $\tau = 0.5$ s
  (a faster leader only increases $h$, so the true winning set is the code's) and counts every $h > 70$ m as safe (maintainer's decision, 2026-12-07).

### Partial entries: what is missing

| ID | missing in the source |
|---|---|
| `acc2d_l4dc` | input set (taken from the original experiment script) |
| `vehicle_ct_saoud`, `vehicle3d_ct_saoud` | state set as a set (read from Table I, the grids and a reported volume); the discretisation used for $\tau = 0.5$ |
| `acc_force_ifac` | how the Euler step treats the velocity saturations (the entry clips the velocities, which keeps the step monotone); the symbol $a$ in eq. (16) |
| `lotka_volterra_2d` | the terms $a_{11}, a_{22}$ in the printed equation (see above) |
| `lotka_volterra_2d_euler` | the step $\Delta t = 0.1$ (from the author's code) |
| `nonlinear_chain_10d`, `nonlinear_chain_10d_open` | the input set (from the author's script); the open chain is not printed |
| `vehicle_reach_ajeleye`, `vehicle_reach_kazemi` | the obstacle coordinates (drawn only; taken from the SCOTS vehicle example, which matches the figures); Kazemi et al.: the sampling period (0.3 of the SCOTS example assumed); Ajeleye et al.: Table I is an image, its absolute numbers are not copied |
| `unicycle_mpc_safe`, `unicycle_mpc_online` | obstacle and region coordinates (figures only); the Euler step of the 2023 paper; how data were drawn |

### Not entered yet

These catalogue systems are not in the suite, because a value could not be read at its
source:

- **C2, vehicle path planning** (Reissig, Weber, Rungger 2017): the obstacle list is printed
  in none of the papers checked, and the examples section of the original paper could not be
  opened. The Dionysos documentation shows a variant on $[0, 4] \times [0, 10]$ with a
  different target, so it cannot stand in for the original.
- **L1 to L3** (Kazemi et al. 2024, Hashimoto et al. 2022, Alanwar et al. 2023): to be
  entered with their methods (roadmap M2, M3), whose reproductions read the same sections;
  L2 and L3 also need the published versions read.
- **L4 and S1 to S6**: stochastic (roadmap M4); the first random entries are P1 to P3 above.

## The record

Since roadmap item M1.5 the record holds the core classes. It is built so that later entries
fit without changing it:

- `system` is a `ddma.core.DiscreteTimeSystem`, `ContinuousTimeSystem` or `LinearSystem`
  (with the state and input sets, a time-domain object, the disturbance and any measurement
  noise), or, for the two static maps, a `ddma.core.SetValuedMap`
  $F(z) = \{f(z, w) : w \in W\}$ (here $f(z) + W$) with `evaluate(z, w)`. The time domain
  is an object; ask with `ddma.core.is_discrete_time(b)`, `is_continuous_time`,
  `is_static_map`. `DiscreteTime(period=tau)` carries the step the M0.3 record gave as `tau`
  (`lorenz_tac`, `acc_force_ifac`, `unicycle_mpc_online`); the three cruise-control entries
  are Euler models too, with their step `T0` in `setup["parameters"]` and no period on the
  time domain. `system.known_part` holds a known part $g$ when the source has one.
- `sets["X"]` and `sets["U"]` (`sets["Z"]` for a map) are the system's own sets; the data
  domains `X_data`, `U_data` and the specification sets stay in `sets`.
- The signature defaults of the core records are ddma conventions, not values read from the
  sources: outputs $Y = X$ with $H$ the identity, initial set $X_0 = X$, and a uniform draw
  on $W$ where the source gives no data law. Where the source states an initial set, the
  entry uses it (see "Initial sets" above: `unicycle_mpc_safe` starts at $(0.3, 0.3)$; leaving
  the heading free in $[-\pi/2, \pi/2]$ is ddma's choice, the source gives no initial
  heading set).
- Sets are objects with `contains`; boxes and finite sets (the modes of switched
  systems) also have `dim` and `sample`, which the core set protocol treats as optional
  capabilities; zonotopes or polytopes add a new set type, not a new field.
- `noise` is a read-only view of the system: the process disturbance $W$
  (`system.disturbance.support`), the measurement noise (`system.measurement_noise`) and, for
  stochastic systems, a distribution (`noise.random` for the noise of a random system, the word `"continuous_time"` in continuous time,
  {doc}`random-systems`); `noise.kind` is `"none"`, `"bounded"` or
  `"stochastic"`. How the source drew $w$ for its data is `setup["data_law"]`.
- `spec.kind` covers safety, reach-avoid, assume-guarantee contracts and LTL formulas over
  named sets.

Sets follow the core set protocol of M1.1 (only `contains` is required).

## Adding an entry

1. Write `src/ddma/benchmarks/<id>.py` with a `benchmark()` function, and register it in
   `ddma/benchmarks/__init__.py`. Copy every value from the source and cite it in `source`
   (key of `docs/references.bib`, section and equation); a value that is not in the source
   goes in `notes` and makes the status `"partial"`.
   The location cites the equation (`eq. (n)`), or says `unnumbered` when the source
   prints the equation without a number.
2. Write `matlab/+ddma/+benchmarks/<id>.m` with the same fields and add the ID to
   `ids.m`; regenerate the reference with `python matlab/tests/make_reference_benchmarks.py`.
3. If a reproduction script exists, add a test in `tests/test_benchmarks.py` that compares
   the entry with it.
