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
| **IFAC 2026 (controlled invariant sets)**, Sec. 6.1, cruise control, 1000 points (Fig. 1) | 2,334,263 valid intersections, 61 skyline points, maximal safe inputs from about 0 to −3500 N; 80 s + 30 s | with the author's seed and data law and the placeholder W = ±0.01 the script ran: exactly 2,334,263 intersections and the same 61 points and inputs (−3936 to +53 N); about 4 s + 7 s. Not certified for the stated leader-force range: hard braking takes all 183 (corner, input) pairs out of their lower sets and 119 out of the whole region; the sound formulation certifies nothing | ✅ reproduced exactly (not certified, note 8) |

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

**6b. Thesis, Chapter 3 with the map known (model-based parent).** `reproductions/thesis_ch3_model.py`: the Sec. 3.4 example with f evaluated exactly (`ddma.jacobian_image`). On the 51 × 51 partition µ = 2.267 (vertex values, eqs. 3.26–3.27), 1.933 (LP, eqs. 3.24–3.25, and 3 points per axis); the data-driven approaches 4 and 5 stay above these values and approach them as data grow (2.305 and 1.966 at 10⁷ points). The thesis reports no model-based numbers; the script shows the limit of its Fig. 3.6. See docs/methods/makdesi2023bounded.md.

**7. Embeddings paper, Lotka-Volterra (Sec. 7.1): model description.** `reproductions/ifac_embeddings_lv.py`. The paper's code (author's confirmation, 2026-12-06) takes an Euler step of dt = 0.1 with self-regulation a₁₁ = a₂₂ = 1.2: xᵢ⁺ = xᵢ + dt (xᵢ (1 − aᵢᵢ xᵢ − aᵢⱼ xⱼ) + uᵢ), so ∂fᵢ/∂uᵢ = 0.1. The printed equation omits dt and aᵢᵢ (though a₁₁ = a₂₂ = 1.2 is listed below it), and prints ∂fᵢ/∂uᵢ = 1; its Jacobian bounds [−1.9, 0.7] and [−0.3, −0.1] are the code's formulas at dt = 1. The script uses the exact bounds at dt = 0.1 ([0.71, 0.97] and [−0.03, −0.01]). The model description in the paper should be corrected in a later version; the result stands.
- The published run: the author's script (`examples/compute_invariance_new_examples.py` in the paper's code, read 2026-12-06) seeds NumPy's legacy generator with 42 and draws 200 uniform samples. Drawing a state and then an input per sample (`published_data`) gives exactly the published 279 pairs, none of which fails on the true dynamics. The seed and sample count are the script's; the per-sample draw order is the one that reproduces the count.
- The pair count depends strongly on the sample: 66 to 270 over 20 other seeds (the author saw 84 to 225 over 6), so the script also reports that spread.
- Every certified box is checked on the true dynamics, exactly (f is monotone on X × U at dt = 0.1, so the image's extremes are at box corners; smallest margin about 1e-6) and with random states and inputs from its input box: no box fails.
- The printed model (dt = 1, printed bounds) certifies no pair, which is why the comparison harness finds nothing on the `lotka_volterra_2d` entry (the printed form); the entry `lotka_volterra_2d_euler` is the model the code ran.

**8. Controlled invariant sets paper, cruise control (Sec. 6.1, Fig. 1): what is certified.** `reproductions/ifac2026_acc_invariant.py`. The author's script (`Code/test_acc_example.py`, read 2026-12-09) seeds NumPy's legacy generator with 42, draws z, h, v_f, u and the leader force a uniformly per sample, steps eqs. (14)–(17) by Euler (τ = 0.8 s, velocities clipped only inside the vector field) and gives the algorithm the placeholder W = [−0.01, 0.01] per state coordinate. With these data `ddma.invariance.monotone_envelope` returns the same 61 corners and maximal inputs as the author's result file (`reproductions/data/ifac2026_acc_published_skyline.csv`; inputs agree to 5e-11 N), and the enumeration of Algorithm 1 gives the published 2,334,263 distinct valid intersections.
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
