# Reproducing the papers with ddma

This report re-runs the numerical experiments of the three papers behind `ddma`, and of Chapter 3 of the thesis:

- **L4DC 2021**: *Data-Driven Abstraction of Monotone Systems*
- **ADHS 2021**: *Efficient Data-Driven Abstraction of Monotone Systems with Disturbances*
- **TAC 2024**: *Data-Driven Models of Monotone Systems*
- **Thesis, Ch. 3**: A. Makdesi, *Data-driven abstractions for the safe learning of nonlinear systems*, Université Paris-Saclay, 2023, Chapter 3 (systems with bounded derivatives)

Each experiment has a script in `reproductions/`. The results are saved as JSON and figures in `reproductions/results/`. The numbers reported below are checked in CI: `python reproductions/check_numbers.py --full` re-runs every script and compares its output with `reproductions/expected/` (timings excluded).

**Hardware.** The `ddma` timings in the summary were measured with v0.12.2 (2 threads) on a 2-core cloud container with 8 GB RAM, in November 2026; the tables under "Speed" are older measurements comparing versions. The papers used MATLAB on a desktop (L4DC: Intel i7 at 2.9 GHz, 8 GB). Times are indicative only.

**Safety checks.** Every synthesized controller is also run in closed loop on the *true* plant: 200 random starting states × 300–500 steps, with random disturbances. A run counts as a violation if it leaves the specification or the controller's domain.

## Summary

| Paper, experiment | Paper reports | ddma | Verdict |
|---|---|---|---|
| **TAC V-A**, Fig. 9: µ vs number of data points (K = 100) | µ ≈ 2.7 → 2.47 from 10⁶ to 10⁷ points; time in seconds (axis up to 7 s) | µ = 2.703 → 2.470; 0.08 → 0.8 s | ✅ reproduced |
| **TAC V-A**, Fig. 10: µ vs partition size (10⁶ points) | µ from ≈ 18 down to ≈ 2.7 at 10⁴ cells; 0.3–0.65 s | µ = 15.4 → 2.70 at 10,201 cells; 0.05–0.09 s | ✅ reproduced |
| **TAC V-A**, Fig. 8: map contains F | visual | contains F at 200,000 random queries | ✅ |
| **TAC V-B**, cruise control, 10⁶ points, 51⁴ grid | fit 0.633 s; controllable set (Fig. 11) | fit 0.47 s on 4-D grid (0.10 s on the (v_f, u) grid); abstraction 0.20 s; synthesis 0.24 s; 27.9 % of the safe cells; **0 violations** | ✅ reproduced |
| **TAC V-C**, Lorenz: derivative bounds (scenario LP) | J and w table | Close to the table: e.g. J₂₁ ∈ [0.183, 0.378] (paper [0.185, 0.377], true [0.18, 0.38]); w·T₀ = [0.002, 0.033, 0.030] (paper [0.005, 0.059, 0.058]); Prop. 9 with N = 950,000 independent pairs: violation ≤ 1.45·10⁻⁵ per output at β = 10⁻⁶, as in the paper (< 2·10⁻⁵); all three outputs together ≤ 4.4·10⁻⁵ with confidence 1 − 3·10⁻⁶ | ✅ with the LP weighting of note 3 |
| **TAC V-C**, Lorenz: abstraction + invariant | 10⁸ points, 101⁴ cells, 929 s; invariant (Fig. 12) | **Same size** (10⁸ points, 104 M cells) on an 8 GB machine: model 149 s + abstraction 4.6 s = 154 s; invariant 7.7 s (50 s before v0.3); invariant = 81 % of the cells (80 % before the data split of `estimate_derivative_bounds`); **0 violations**; peak memory 4.3 GB | ✅ reproduced at full scale |
| **ADHS**, Fig. 3: µ vs number of data points | µ ≈ 2500 → 1700, 150–650 s per abstraction | With the settings of the original experiment scripts (note 2): their saved output is 4010 → 3280, ddma gives 3888 → 3158; 0.02–0.15 s | ✅ matches the original scripts |
| **ADHS**, Fig. 5: µ vs partition size (10⁴ points) | decreasing, 3.5·10⁴ → 0.5·10⁴ | decreasing, 4.6·10⁴ → 806 | ✅ trend reproduced (values depend on the settings, note 2) |
| **ADHS**, Fig. 6: controllable set, assume-guarantee contract | visual | 72.5 % of the safe cells; **0 violations** | ✅ |
| **Thesis 3.4**, Fig. 3.6: µ vs number of data, five approaches (51 × 51 cells) | µ decreases for all approaches; 3 and 5 (LP final step) end lower than 1, 2, 4; 5 is the tightest | same ordering at every data size (5 < 3 < 4 ≈ 2 < 1); µ at 10⁷ points: 2.51, 2.31, 2.01, 2.31, 1.97 (approaches 1–5) | ✅ trend and ranking reproduced (values: note 6) |
| **Thesis 3.4**, Figs. 3.7–3.8: time vs number of data | 1, 2, 4 linear in the data; 3, 5 dominated by the LP below 10⁶ points, then growing | same shapes: 1, 2, 4 linear (about 0.9–2.2 s at 10⁷; growth fastest); 3, 5 flat at 0.15–0.4 s up to 10⁶, about 1.7 and 1.2 s at 10⁷ | ✅ |
| **Thesis 3.4**, Fig. 3.9: µ vs number of cells (10⁴ points) | µ decreases with the number of cells; the approaches come together | µ from 12.6–20.1 (36 cells) to 2.3–3.1 (2,500 cells); the gaps between approaches shrink | ✅ trend reproduced |
| **Thesis 3.4**, Fig. 3.5: bounds contain F | visual | all five approaches contain F at 200,000 random queries (10⁷ points) | ✅ |
| **L4DC**, exact abstraction from 300 transitions | abstraction 923 s + invariant 341 s (Fig. 5) | 90,601 states × 301 inputs: abstraction 0.47 s + invariant 0.55 s; invariant = 63.5 % of the safe set; **0 violations** | ✅ reproduced |
| **IFAC 2026 (embeddings)**, Sec. 7.1, Lotka-Volterra, 200 points | 279 invariant pairs, 2.5 s; invariant set of Fig. 1 covering most of X | with the model and seed the code ran (Euler, dt = 0.1, seed 42): exactly 279 pairs; over 20 other seeds 66–270 (median 183), union covers 61–94 % of X, 0 one-step violations on the true dynamics in 10⁶ samples; 0.01 s per run | ✅ reproduced exactly (printed model differs, note 7) |
| **IFAC 2026 (controlled invariant sets)**, Sec. 6.1, cruise control, 1000 points (Fig. 1) | 2,334,263 valid intersections, 61 skyline points, maximal safe inputs from about 0 to −3500 N; 80 s + 30 s | with the author's seed and data law and the placeholder W = ±0.01 the script ran: exactly 2,334,263 intersections and the same 61 points and inputs (−3936 to +53 N); about 4 s + 7 s. Not certified for the stated leader-force range: hard braking takes all 183 (corner, input) pairs out of their lower sets and 119 out of the whole region; the sound formulation certifies nothing | ✅ reproduced exactly (not certified, note 9) |
| **IFAC 2026 (embeddings)**, Sec. 7.2, 10-dimensional nonlinear chain, 1000 points | invariant set in under 60 s; Fig. 2 draws the lower and upper corners of the certified boxes (two of each, read off the figure) | with the model and seed the code ran (open chain, seed 42): exactly the two boxes of Fig. 2 (corners within 0.007 of the values read off the figure); 0.2 s; both boxes hold on the true dynamics with margin 0.085; over 20 other seeds 0–4 boxes (median 1) | ✅ reproduced exactly (printed model differs, note 8) |

## Reproduced with our own data

Results whose data the paper does not print (a randomly chosen system, a projection, a tool's input file, a model's output map). ddma generates that data itself, with seeded scripts, and checks the paper's **qualitative claims** (bounds hold, rankings, trends). Printed numbers are not expected to match unless the generated data turns out to be the paper's (the helicopter below).

| Paper | Result | Data generated here | Claims checked | Outcome | Script, test |
|---|---|---|---|---|---|
| Girard, Pappas 2007 (Automatica) | Sec. 6.1, 10-dimensional system, approximations of dimension 5 and 7, Fig. 1 | the projections (best invariant subspace per dimension, spectral projection) and 16 unsafe disks around the reach set | SDP precision much smaller than Lyapunov; dimension 7 much smaller than 5; unsafe disks exist that dimension 7 proves safe and dimension 5 cannot, and smaller ones that dimension 5 already proves; the precision bounds simulated output errors | all hold: SDP/Lyapunov 8.6/17.9 (dim 5), 0.088/0.413 (dim 7); a band of such disks at all 16 centres; simulated errors 7.7 and 0.032 | `reproductions/girard2007_own_data.py`, `tests/test_girard2007_own_data.py` |
| Girard, Pappas 2007 (TAC) | Sec. 8.2, 100-dimensional system (6 unstable states, random stable part) with 6- and 10-dimensional approximations, Fig. 1 | the whole system (a normal and a non-normal random family, seeds 0-4), the initial box (stable part of its centre scaled by 1, 0.1 or 0), horizon, unsafe disks | the precision bounds the output error; the 10-dimensional approximation decides safety where the 6-dimensional one cannot, for an unsafe set smaller than the reach set (Fig. 1) | the bound holds on all 30 systems. Fig. 1 is reproduced only when the initial set lies close to the unstable subspace and the stable part is normal: 4 of 5 systems at scale 0.1, 5 of 5 at scale 0; never at scale 1 (deciding radii 1.5-10.5 times the reach-set width), never for the non-normal family, where the 10-dimensional precision is often no tighter. So the figure depends on choices the paper does not print (finding F-30). The script pairs x2(0) = H x1(0), an upper bound of the paper's game, and uses C2 = C P instead of (5.1)'s C H⁺ (equal for a normal system) | same |
| Meyer, Devonport, Arcak 2019 (TIRA, HSCC) | Sec. 5, traffic network: the four boxes of Fig. 2 and the scalability statement of Table 1 | the Jacobian bounds given to TIRA (global bounds of the generalised Jacobian of the min functions, derived here) | every box contains 1000 sampled successors; the sampled-data method with interval arithmetic is dominated by the interval matrix exponential and scales much worse | both hold: the exponential takes about 90 % of that method's time at n = 21-40 and grows about tenfold from n = 21 to 40, the box image two- to threefold (times vary between machines, so only the share is tested); the box coordinates of Fig. 2 are not printed | `reproductions/hscc2019_tira.py`, `tests/test_interval_reachability.py` |
| Tran et al. 2017 | Table 4, helicopter (28 states, 6 inputs, 2 outputs): Theorems 1 and 3 and the simulation-based e2 | the output map, inferred as y = (x2, x3): the only pair of state coordinates that gives Table 4's e1 and e2 (matrices A, B from ReachabilityModels.jl, MIT licence, the SpaceEx helicopter) | Theorem 3 e2 and Theorem 1 e1 as printed; the simulation-based e2 is not an upper bound (literature erratum, MAJOR) | numbers match: e2 0.0017-0.0018 / 0.029 / 1.0 (printed 0.0017 / 0.029 / 1; the k = 20 tail sum and whether Theorem 1 is refused as singular depend on the LAPACK build, since σ₂₈/σ₁ ≈ 5·10⁻⁹) and e1 (0.28, 0.95), (0.27, 0.94), (0.27, 0.93) (printed (0.28, 0.95), (0.28, 0.95), (0.27, 0.93)) for k = 20, 16, 10; the worst-case input exceeds the simulation-based e2 by 2.2-5 times, as for the other benchmarks | `reproductions/deds2017_tran.py`, `tests/test_reduction.py` |

Not done this way, and why:
- **Harapanahalli et al. 2024 (immrax), neural-network controller:** a network trained here would test our training, not the paper's verified closed loop; the result needs the authors' weights.
- **Zamani et al. 2012, Fig. 1:** the paper's own construction (4.1) wins nothing with the printed parameters (literature erratum, MAJOR); a transition rule invented here in place of Pessoa's either repeats that result (sound rules) or certifies nothing (unsound ones).
- **Girard, Pola, Tabuada 2010, controller maps:** nothing to generate; sizes and winning counts are already reproduced.
- **Tran et al. 2017, motor control system:** the paper prints no description or matrices of the model, and its model files (verivital.com/hyst/pass-orderreduction) could not be reached; a motor model made up here would not test Table 4.
- **Kazemi et al. 2024 and Weber et al. 2017:** possible (own SCOTS settings; own pendulum parameters on a scaled-down grid), left for a follow-up thread.

## Not yet reproduced

Results of any paper ddma implements (not only the papers above) that are **not** regenerated yet, with the reason and what would unblock them. Every method thread that leaves a reported result unreproduced adds a row here, and removes it when the result is reproduced. Details are on each method page.

| Paper | Result not reproduced | Why | What would unblock it | Method page |
|---|---|---|---|---|
| Yordanov et al. 2012 (TAC), as in Belta, Yordanov, Aydin Gol 2017, Ch. 9 | Example 9.2, two tanks: strategy from regions 1-48 with stuttering inputs, 29-48 without | ddma gets 1-44 and 10-14, 16-44. With the printed data region 49 can only be kept in X by u = 0, so Alg. 17 line 13 removes it and, through it, 45-48 (suspected error in the book); the gap without stuttering is unexplained (ddma's larger set passes 68 simulated closed loops) | the TAC paper's text or the conPAS2 example files | {doc}`yordanov2012temporal </methods/yordanov2012temporal>` |
| same | Examples 9.3-9.4, toggle switch: 949 / 684 / 222 input regions (42 deterministic, 109 stuttering); Ex. 9.3 with stuttering: no strategy from 13-20 | the region thresholds are not printed (ddma infers them): ddma gets 887 / 612 / 257 (40, 113) and no strategy from 17-20; Ex. 9.3 without stuttering and Ex. 9.4 both ways match | the thresholds (TAC paper or conPAS2 files) | {doc}`yordanov2012temporal </methods/yordanov2012temporal>` |
| same | Figs. 9.3-9.6 (closed-loop trajectories) | initial states not printed; ddma simulates closed loops from sampled states of the winning regions instead (`--figure`) | the initial states | {doc}`yordanov2012temporal </methods/yordanov2012temporal>` |
| Weber, Rungger, Reissig 2017 (TAC) | Sec. VI, double pendulum on a cart: 55.7e9 vs 30.3e9 transitions, 46 % / 51 % / 35 % fewer transitions / time / memory | model parameters are in Graichen, Treuer, Zeitz 2007 (Automatica), not available here; the full run needs 206 GB | the Graichen et al. paper (then a scaled-down grid); a substitute on the aircraft of Reissig et al. 2017 supports the claims | {doc}`weber2017optimized </methods/weber2017optimized>` |
| Harapanahalli et al. 2024 (immrax) | Sec. 4.1, vehicle with a neural-network controller (Table 2, Fig. 2) | network weights not distributed | the authors' weights | {doc}`harapanahalli2024immrax </methods/harapanahalli2024immrax>` |
| Kazemi et al. 2024 (NAHS) | Tables I-III (runtimes, winning domains), Figs. 1-10, the refinement of Sec. V, Table IV | settings not fully stated (SCOTS itself now runs in CI, {doc}`scots </methods/scots>`, and gives the same winning sets as ddma's solvers, so the tool is no longer the blocker) | the authors' code or settings | {doc}`kazemi2024 </methods/kazemi2024>` |
| Rungger, Zamani 2016 (HSCC, SCOTS tool paper) | Sec. 4.1, Table 1: vehicle transitions 37,316,812 (SCOTS #1) and 18,991,758 (SCOTS #2), run times | SCOTS v0.2 with the v0.2 example's settings gives 50,509,237 and 23,881,121 (+35 %, +26 %); the paper prints neither inputs, growth bound, obstacles nor integrator, and used v0.1 (BDDs) | the SCOTS v0.1 vehicle example code (public at gitlab.lrz.de/hcs/SCOTS) built in CI | {doc}`scots </methods/scots>` |
| Tran et al. 2017 | Table 4 motor-control model, SpaceEx runs (Table 5), switched system (Sec. 5) | the motor model is not described in the paper and its files were not reachable; SpaceEx not wired in (the helicopter is reproduced, see above) | the motor model files; a SpaceEx adapter | {doc}`tran2017order </methods/tran2017order>` |
| ADHS 2021 | Figs. 2 and 4: time of execution against the number of data points and against the partition size | ddma builds the abstraction with the TAC sweep (Proposition 5), not with the ADHS algorithm, so its times are not the paper's curves (they are given in the Fig. 3 row) | the ADHS algorithm as a reference implementation, if the time curves are wanted | (this page) |
| Ajeleye, Lavaei, Zamani 2023 (L-CSS) | Table I: transitions, time, memory and controller domain (927,916 states), against Kazemi et al. | Table I is not consistent with Eqs. (13)-(14) as printed (method page, finding 3); SCOTS, which the paper used for synthesis, now runs in CI ({doc}`scots </methods/scots>`) and is not the blocker | the authors' code or settings | {doc}`ajeleye2023 </methods/ajeleye2023>` |
| Ajeleye, Lavaei, Zamani 2023 (L-CSS) | Sec. IV, the optimised grid of Eq. (16), $\eta_x^* \approx [0.0669, 0.0669, 0.1899]$ | (16) is in ddma (`ddma.methods.growth_bound.optimal_grid`), but with program (13) as printed its optimum follows the column in which the solver puts the bias (equal disturbance bounds on $x_1, x_2$): $[0.278, 0.0055, 0.530]$ or $[0.0045, 0.306, 0.595]$; the printed grid also has a 4.9 % larger cell volume than the initial one (method page, finding 4) | the authors' fitted matrices or code | {doc}`ajeleye2023 </methods/ajeleye2023>` |
| Ajeleye, Lavaei, Zamani 2023 (L-CSS) | Fig. 4: time and transitions against the sub-cell size (the sample counts $N = (0.3/\hat\eta)^3$ are reproduced) | with (13)-(14) every reach box on the 0.3 grid leaves $X$ (radius at least 3.63 > 3.52 in $x_3$), so no transition, against $3 \cdot 10^7$-$8 \cdot 10^7$ printed; the printed times are out of reach for (13) (finding 5) | the authors' code or settings | {doc}`ajeleye2023 </methods/ajeleye2023>` |
| Ajeleye, Lavaei, Zamani 2023 (L-CSS) | Fig. 2: closed loop of the vehicle in the maze | the maze entry exists (`vehicle_reach_ajeleye`), but with (13)-(14) the reach radius on the optimised grid is about 1.6-1.75 per coordinate, three times the target's width; the full maze run (corrected bias) wins nothing outside the target | as Table I | {doc}`ajeleye2023 </methods/ajeleye2023>` |
| Reissig, Weber, Rungger 2017 (TAC) | Sec. IX-B, aircraft landing: the reach-avoid controller (26 s) and the closed loop of Fig. 7 | only the transition count is regenerated; synthesis on the full abstraction (about 9.5·10⁹ transitions) was not attempted | a run on the maintainer's computer, or the reach-avoid on a coarser grid as a first check | {doc}`reissig2017 </methods/reissig2017>` |
| Girard, Pola, Tabuada 2010 (TAC) | Sec. 5.1-5.2, the controller maps of the figures | model sizes and winning counts are reproduced; the maps are compared only as pictures, not cell by cell | the authors' controller data | {doc}`girard2010approximately </methods/girard2010approximately>` |
| Pola, Girard, Tabuada 2008 (Automatica) | Sec. 6, pendulum: the 25-state symbolic model (Fig. 1) and the controller for the specification P₁P₁P₂P₁P₁ (input sequences; x₁ ∈ [−0.65, −0.15] at t = 4; Fig. 2) | the stated ε, τ, η, μ do not satisfy (6.3) with a valid β (literature erratum 71, MAJOR); only the constants are regenerated | regenerate the model and the controller with the printed parameters, marked uncertified, and with parameters that satisfy (6.3) | {doc}`pola2008approximately </methods/pola2008approximately>` |
| Zamani, Pola, Mazo, Tabuada 2012 (TAC) | Sec. 5, vehicle: reach-and-stay controller of Fig. 1 | the finite model of (4.1) with the printed parameters wins no state outside the target (MAJOR for the example); the paper used Pessoa with an unstated transition rule | Pessoa's transition rule (a Pessoa run) | {doc}`zamani2012symbolic </methods/zamani2012symbolic>` |
| Hsu, Majumdar, Mallik, Schmuck 2018 (HSCC) | the experiments of the HSCC multi-layered paper | that paper was not read; ddma reproduces the examples of the lazy-abstraction paper (arXiv:1804.02722, Figs. 3-5) | read the HSCC paper and check whether its examples differ | {doc}`hsu2018multilayered </methods/hsu2018multilayered>` |
| Meyer, Devonport, Arcak 2021 (book) | examples outside Sec. 10.2 | only the marine vessel of Sec. 10.2 is regenerated; the matrix-measure growth bounds (Secs. 6.2, 6.4) and the methods of Chs. 7-9 are not in ddma | those methods, then their examples | {doc}`meyer2021interval </methods/meyer2021interval>` |
| Geretti et al. 2023 (ARCH-COMP23 nonlinear report) | Table 4 apart from the LALO20 widths: the other benchmarks and the tools' times | ddma calls CORA and JuliaReach on LALO20 only | adapters for the other benchmarks of the report | {doc}`outside-reachability-tools </methods/outside-reachability-tools>` |
| Wetzlinger et al. 2023 (TAC, CORA's automated tuning) | the paper's results on the ARCH linear instances | CORA's verification algorithm (`verify`) is not wired in; ddma runs CORA's full tube, which leaves ISS01 undecided on the CI runner | wiring in CORA's `verify` | {doc}`grid-free-verification </methods/grid-free-verification>` |
| Jin et al. 2020, 2022; Wood, Zhang 1996; Weng et al. 2018; Calliess et al. 2020; Milanese, Novara 2004 | the estimates reported in each source's examples | ddma implements the estimators (or close forms of them) but no script regenerates the sources' examples; Weng et al. need trained neural networks | one script per source whose example is fully printed | {doc}`bound-estimators </methods/bound-estimators>` |

## Notes

**1. Input range for L4DC.** The paper does not state the input bounds. The script uses u ∈ [−0.4 g, 0.4 g], as in the companion experiment script.

**2. ADHS Figs. 3 and 5: settings.**
- ddma uses the settings of the original experiment scripts: disturbance ±0.05, data inputs in [−4, 4], and the partitions of Figs. 4–5 (1000, 2700, 6400, 11250, 18000 state cells). `reproductions/adhs_script_params.py` runs them.
- With these settings the scripts' saved output is µ = 4010 → 3280 for 10⁵ … 8·10⁵ samples; ddma gives 3888 → 3158, within about 3 % (random data).
- The absolute values of µ depend on these choices (partition, input range, and how cells next to the unbounded outer cells are counted). Varying them gives curves in the range of the published figure (2700–3000 → 2200–2500).

**3. Lorenz: weight of the disturbance term in the LP.**
- The scenario LP that estimates the derivative and disturbance bounds weighs the disturbance term. `ddma.estimate_derivative_bounds` exposes this weight as `w_weight` (1 is equation (32)). The reproduction uses 50, as in the original experiment code: this gives bounds close to the paper's table and the 67 % invariant set at 51⁴ cells.
- With `w_weight=1` the derivative bounds are very close to the true ones but the disturbance bounds are larger (w·T₀ = [0.005, 0.061, 0.045]); the invariant set at 51⁴ cells covers 63.6 % of the cells. (Before `estimate_derivative_bounds` split the data between its two steps it was empty, with w·T₀ = [0.005, 0.068, 0.110]: the result is sensitive to the random pairs.)
- The guarantee of Proposition 9 holds for any weight, because the LP uses other data points than the disturbance step; the weight only trades derivative bounds against disturbance bounds.
- With the *true* bounds, the invariant set at 51⁴ cells covers 71 % of the cells.

**4. Lorenz at full scale on an 8 GB machine.** Done naively, 101⁴ cells × 3 outputs × 2 maps needs about 10 GB as float64. Three changes bring the peak down to 4.3 GB:
- Each output is learned only on the variables it depends on: x⁺ on (x, y), z⁺ on (x, y, z), y⁺ on (x, y, z, u).
- Bounds are stored as float32, rounded outward so they stay sound; the C++ kernel writes float32 directly.
- The 10⁸ samples are processed in batches whose maps are intersected (TAC Proposition 3). Successor indices take 1 byte each.

Command: `python reproductions/tac_lorenz.py --full`.

**5. Half-open cells and assume-guarantee contracts.** With cells [a, b), a state exactly on the upper boundary of the assumed range belongs to the next cell. `ddma` therefore applies environment assumptions at the level of cells: successor sets are restricted to the cells inside the assumption box. Simulated environments must keep the assumed variable in [a, b).

**6. Thesis, Chapter 3: settings and the five approaches.**
- Script: `reproductions/thesis_ch3.py` (5 random data sets per point, as in the thesis). F(z) = cos z₁ + 0.5 cos z₂ + d, d ∈ [−0.1, 0.1], z ∈ [−π, π]², derivative bounds ∂f/∂z₁ ∈ [−1, 1], ∂f/∂z₂ ∈ [−0.5, 0.5], partition of the TAC experiments with K₁ = K₂ = 50 and c = 0.01 (51 × 51 cells). µ is computed as in the TAC paper, on the cells where the bounds are finite.
- The approaches are `BoundedDerivativeModel(method=...)`: 1 `"two_matrix"`, 2 `"all_matrix"`, 3 `"lin_mono"`, 4 `"growth"`, 5 `"lin_growth"`.
- With these settings µ lies between 2 and 4 in Fig. 3.6 (published axis: about 6 to 20) and between 2.3 and 20 in Fig. 3.9 (published axis: up to about 60). The ordering of the approaches and the shape of the curves match. The absolute values depend on settings the chapter does not list (derivative bounds used, how the margin cells are counted).
- Growth cones: the vertex values (eqs. 3.20–3.21) are computed exactly with one forward and one backward running min/max per axis, the fixed point of Proposition 11. The "Lin + Growth" step (eqs. 3.24–3.25) uses, for each cell vertex v, the cone slopes that hold inside the cell (∂f upper bound along coordinates where v is the lower corner, lower bound where it is the upper corner, and the reverse for the lower bound).
- LP final steps: all cells are solved as one block-diagonal linear program per batch; the bound kept is the weak-duality bound from the solver's multipliers, so it is sound whatever the solver tolerance.
- Times: ddma runs every approach in Python/C++; the thesis ran 1, 2, 4 in C++ and 3, 5 in MATLAB, so the two groups are compared separately there.

**6b. Thesis, Chapter 3 with the map known (model-based parent).** `reproductions/thesis_ch3_model.py`: the Sec. 3.4 example with f evaluated exactly (`ddma.methods.jacobian_image`). On the 51 × 51 partition µ = 2.267 (vertex values, eqs. 3.26–3.27), 1.933 (LP, eqs. 3.24–3.25, and 3 points per axis); the data-driven approaches 4 and 5 stay above these values and approach them as data grow (2.305 and 1.966 at 10⁷ points). The thesis reports no model-based numbers; the script shows the limit of its Fig. 3.6. See docs/methods/makdesi2023bounded.md.

**7. Embeddings paper, Lotka-Volterra (Sec. 7.1): model description.** `reproductions/ifac_embeddings_lv.py`. The paper's code (author's confirmation, 2026-12-06) takes an Euler step of dt = 0.1 with self-regulation a₁₁ = a₂₂ = 1.2: xᵢ⁺ = xᵢ + dt (xᵢ (1 − aᵢᵢ xᵢ − aᵢⱼ xⱼ) + uᵢ), so ∂fᵢ/∂uᵢ = 0.1. The printed equation omits dt and aᵢᵢ (though a₁₁ = a₂₂ = 1.2 is listed below it), and prints ∂fᵢ/∂uᵢ = 1; its Jacobian bounds [−1.9, 0.7] and [−0.3, −0.1] are the code's formulas at dt = 1. The script uses the exact bounds at dt = 0.1 ([0.71, 0.97] and [−0.03, −0.01]). The model description in the paper should be corrected in a later version; the result stands.
- The published run: the author's script (`examples/compute_invariance_new_examples.py` in the paper's code, read 2026-12-06) seeds NumPy's legacy generator with 42 and draws 200 uniform samples. Drawing a state and then an input per sample (`published_data`) gives exactly the published 279 pairs, none of which fails on the true dynamics. The seed and sample count are the script's; the per-sample draw order is the one that reproduces the count.
- The pair count depends strongly on the sample: 66 to 270 over 20 other seeds (the author saw 84 to 225 over 6), so the script also reports that spread.
- Every certified box is checked on the true dynamics, exactly (f is monotone on X × U at dt = 0.1, so the image's extremes are at box corners; smallest margin about 1e-6) and with random states and inputs from its input box: no box fails.
- The printed model (dt = 1, printed bounds) certifies no pair, which is why the comparison harness finds nothing on the `lotka_volterra_2d` entry (the printed form); the entry `lotka_volterra_2d_euler` is the model the code ran.

**8. Embeddings paper, nonlinear chain (Sec. 7.2): model description.** `reproductions/ifac_embeddings_chain.py`, figure `reproductions/results/ifac_embeddings_chain_fig2.png`. The paper prints a ring (indices modulo N = 10) and gives no input set. The author's script (`examples/compute_invariance_new_examples.py`, class `HighDimNonlinearChainSystem`, read 2026-12-09) runs an open chain with x₀ = x₁₁ = 0 (benchmark entry `nonlinear_chain_10d_open`), inputs uniform on [−0.1, 0.1]¹⁰, the printed derivative bounds without wrap-around entries, and 1000 samples from NumPy's legacy generator seeded with 42, one state then one input per sample.

- The published run: this setup certifies exactly two boxes, and their corners agree with the four lines of Fig. 2 to within 0.007 (the figure was read to about ±0.03; the paper states no number of boxes, and which lower line belongs to which upper line cannot be read from the figure, so the pairing into boxes is assumed). The paper reports only "less than 60 s"; ddma takes 0.2 s.
- Both boxes hold on the true dynamics: the interval image of the chain is exact (each f_i is a sum of functions of distinct variables), and each box contains its image with margin at least 0.085; no violation in 50,000 random one-step checks.
- The result depends strongly on the sample: over 20 other seeds the open chain gives 0 to 4 boxes (median 1; 6 seeds give none). With 3000 points (seed 42) it gives 12.
- The printed derivative bounds are valid; only the lower bound of ∂fᵢ/∂xᵢ₋₁ is loose (exact range [0.1 cos 2, 0.1] = [−0.042, 0.1]; ∂fᵢ/∂xᵢ₊₁ = −0.1 sin xᵢ₊₁ attains ±0.1 on [−2, 2]). With the exact ranges one seed gains a box (0 to 4 boxes over the 20 seeds; 2 on the published data).
- The printed ring with wrap-around bounds gives the same two boxes on the published data (checked in the script and the test; its successors differ only through x₁ and x₁₀), and 0 to 4 on the other seeds; its boxes also hold exactly.

**9. Controlled invariant sets paper, cruise control (Sec. 6.1, Fig. 1): what is certified.** `reproductions/ifac2026_acc_invariant.py`. The author's script (`Code/test_acc_example.py`, read 2026-12-09) seeds NumPy's legacy generator with 42, draws z, h, v_f, u and the leader force a uniformly per sample, steps eqs. (14)–(17) by Euler (τ = 0.8 s, velocities clipped only inside the vector field) and gives the algorithm the placeholder W = [−0.01, 0.01] per state coordinate. With these data `ddma.methods.invariance.monotone_envelope` returns the same 61 corners and maximal inputs as the author's result file (`reproductions/data/ifac2026_acc_published_skyline.csv`; inputs agree to 5e-11 N), and the enumeration of Algorithm 1 gives the published 2,334,263 distinct valid intersections.
- The paper says the leader force in [F_min, F_max] is the disturbance and presents the region as robust to it; the method's disturbance is additive in state units (eq. (1)), and the run did not include the leader in W. One step of hard braking (a = F_min) takes all 183 certified (corner, input) pairs out of their own lower sets, and one random leader force takes 106 out. 119 successors under hard braking, and 56 with no leader force at all, leave the whole region S, so Thm. 1's conclusion fails for this system. Paper erratum 1; benchmark entry `acc_force_ifac`.
- Sound formulation: the leader's effect is an additive w_z ∈ [−τF_max/m, −τF_min/m] = [−1.57, 2.35] m/s. Then category C_z of eq. (10) needs the leader to gain at least τ(F_max − F_min)/m = 3.92 m/s in one step, but it can gain at most τ(F_max − f₀)/m = 1.54 m/s, so C_z is empty for any data set and nothing is certified (new elementary argument made in ddma, not from a published source). This is a limit of the additive-disturbance method, not a proof that no robust controlled invariant set exists.
- The script's Euler step is not monotone at rest (1e-6 threshold, stepped velocities not clipped: a follower just above rest can end at a negative speed), so the published data do not come from a monotone map near v = 0 either; the benchmark entry `acc_force_ifac` clips the stepped velocities.
- The text gives the maximal inputs as "from approximately 0 N down to −3500 N"; the published points range from −3936 N to +53 N (two corners allow a small positive force). Minor.

## Figures

`reproductions/results/` contains the figures in the papers' style:
- `tac_fig8.png`: F and the transparent staircase bounds, with a zoom where the steps are visible.
- `tac_fig9_fig10.png`: time and µ curves.
- `tac_fig11.png`: 3-D controllable set; `tac_fig11_slices.png`: slices.
- `tac_fig12_w50_full_3d.png`: Lorenz invariant set at full scale.
- `tac_fig12_w1.png`, `tac_fig12_w1_slices.png`: the same with `w_weight=1` (equation (32) as written). They show the effect of the weight (note 3).
- `adhs_fig3_fig5.png`, `adhs_fig6.png`: ADHS curves and 3-D controllable set.
- `l4dc_fig5.png`: L4DC invariant set with the data points.
- `thesis_fig3_5.png`: F and the transparent staircase bounds of approach 5, with a zoom where the steps are visible (as `tac_fig8.png`); `thesis_fig3_6_to_3_9.png`: µ and time curves of the five approaches.

They're produced by `ddma.plotting` (`plot_staircase_bounds`, `plot_set_3d`, `plot_set_2d`). MATLAB equivalents are `ddma.plot_bounds` and `ddma.plot_set`, built the same way as the original scripts (the `kron` staircase and `isosurface`). Both were run in real MATLAB (MATLAB Online, November 2026) by `matlab/examples/paper_figures.m`: the staircase bounds of Fig. 8 and the 3-D sets of TAC Figs. 11–12 and ADHS Fig. 6 render as intended. The tests and the cruise-control example also pass there. CI checks the numbers under Octave only, because headless Octave cannot render text.

## Speed

**Algorithms.**
- Computing the fixed-partition map uses the TAC sweep (Proposition 5), which is O(|K| log|Q| + |Q|). ADHS used O(|K|·|Q|·|P|), and L4DC used the data-induced partition with O(|K|^(n+m)) cells.
- Safety synthesis keeps, for each state, a pointer to its first input not yet ruled out. The set only shrinks, so an input that fails once fails for ever and the pointer only moves forward: every state–input pair is examined at most once over the whole fixed point. Reach-avoid re-examines a state only when a cell that just entered the reach set lies in the hull of its successor boxes. Both are exact (tested against the textbook iterations) and run in the shared C++ core (`cpp/ddma_synthesis.hpp`), with a NumPy fallback.

| Synthesis (same abstraction, same result) | v0.2 (witness, NumPy) | v0.3 NumPy | v0.3 C++ | Speed-up |
|---|---|---|---|---|
| L4DC safety, 90,601 states × 301 inputs | 3.9 s | 2.2 s | 0.36 s | 11× |
| L4DC reach-avoid, same abstraction | 6.6 s | 5.0 s | 0.47 s | 14× |
| TAC cruise control safety, 51³ states × 51 inputs | 2.7 s | | 0.18 s | 15× |
| Lorenz safety, 51³ states × 51 inputs | 2.35 s | 1.7 s | 0.30 s | 8× |
| Lorenz safety, 101³ states × 101 inputs (full size) | 42.5 s | 24.6 s | 5.3 s | 8× |

Before v0.2 (re-searching every input each round), L4DC safety took 49 s. In MATLAB/Octave, `ddma.safety` and `ddma.reach_avoid` call the same kernel through `ddma_synth_mex` once `build_mex` has been run.

**Languages.** The header-only C++ kernels (`cpp/ddma_core.hpp` for fitting, `cpp/ddma_synthesis.hpp` for synthesis) are shared by Python (through pybind11) and MATLAB (through MEX files). Fitting:

| Task | Pure Python/NumPy | C++ kernel | Speed-up |
|---|---|---|---|
| Fit, 10⁶ points, 100² grid | 0.075 s | 0.021 s | 3.6× |
| Fit, 10⁷ points, 100² grid | 1.75 s | 0.21 s | 8.3× |
| Fit, 10⁷ points, 1000² grid | 1.86 s | 0.51 s | 3.6× |
| Fit, 10⁶ points, 50⁴ grid, 3 outputs | 1.14 s | 0.65 s | 1.8× |
| Octave: fit, 10⁶ points, 100² grid | 0.86 s (vectorised .m) | 0.038 s (MEX) | 23× |

Both backends give **bit-identical** results; this is tested in both languages. On large grids the run is limited by memory bandwidth, which explains the smaller gains there.
