# Open follow-ups per method

What is left to do on methods that are already in ddma, in one list. A pull request that adds or
extends a method adds its line here, and removes a point when it is done. The milestones are in
the [roadmap](roadmap.md). Results of a paper that ddma does not regenerate are in
[Not yet reproduced](../guides/reproduction.md), not here.

Two points hold for many methods and are not repeated:

- **MATLAB.** Most methods and core parts added since 11 December 2026 are Python only; each
  method page says what exists.
- **Random systems.** The methods for systems with noise are compared with each other once the
  comparison covers probabilities.

"Core change" marks a point that needs a change in `ddma.core`.

## Deterministic systems, grids and sets

| Method | Left to do |
|---|---|
| [Liu and Ozay 2016](../methods/liu2016finite.md) | map of winning states, state count and timings; short delays for input vectors without a list, for models learned from data and with a report of when the input switched |
| [Majumdar, Ozay and Schmuck 2020](../methods/majumdar2020abstraction.md) | boxes open on one side, so that a state on a cell face is told apart (block size 0.2); their refinement method and second example; Büchi goals at run time |
| [Step lengths](../guides/time.md) | for steps that end at an event: MATLAB; several loops on one network with a schedule from their [timed automata](../methods/sharifikolarijani2018formal.md) (needs games on timed automata); [distances that forgive small delays](../getting-started/concepts.md): one clock per part, events that change their order |
| [Implicit equations](../guides/implicit.md) | the reachability method of Althoff and Krogh with the 14-bus power grid; index above 1; limits on the solved variables in specifications |
| [Sets](../guides/sets.md) | the other order reductions of Kopetzki et al. 2017 and the Chisci-based one of Scott et al. 2016; sampling of constrained zonotopes |
| [Families of abstractions](../guides/families.md) | a yes from an abstraction that holds its input for several steps, counted for the original system when every step in between is checked |
| [Reissig and Rungger 2019](../methods/reissig2019optimal.md) | optimal costs on successor boxes without listing every transition (the pendulum's fourth grid needs about 60 GB today); pendulum and homicidal chauffeur as shared benchmarks (core change: ellipses and discs) |
| [Saoud et al. 2026](../methods/saoud2026complete.md) | the data-driven part (Sec. V) and the 3-D example (Sec. VI-C); reach-avoid for the pair |
| [Tabuada and Pappas 2006](../methods/tabuada2006linear.md) | more general observation regions |
| [Makdesi and Zamani 2026](../methods/makdesi2026rectangular.md) | a finer cruise control grid in place of Example 3; the lower bounds on the best volume that would show how far the end point is from the best grid |
| [Girard and Martin 2012](../methods/girard2012synthesis.md) | an entry in the comparison, which needs a closed loop in continuous time; outside disturbances; a target of which only a part is kept invariant; error boxes worked out automatically |
| [Asarin, Dang and Girard 2007](../methods/asarin2007hybridization.md) | a mesh refined where the error is large; exact crossing of cell borders with polyhedra; systems that are hybrid from the start; an entry in the comparison for reachable sets for all times, which needs a benchmark |
| [Liu and Ozay 2019](../methods/liu2019safety.md) | goals beyond staying safe; a wish list of modes that the controller may choose itself; notices with an uncertain mode or time; a shared benchmark in which changes are announced; the car of the source with its own numbers; MATLAB |
| [Kido, Sedwards and Hasuo 2018](../methods/kido2018bounding.md) | models with one function per mode and a dwell time, and for nonlinear modes; delays longer than a period and lost commands; the 2019 paper of the same authors on the Skorokhod distance (no open copy); a benchmark with a delay |
| [Alur and Dill 1994](../methods/alur1994theory.md) | endless runs with zones in place of regions; the untimed automaton as an input of the synthesis solvers; a controller for timed automata (a game) |
| [Behrmann et al. 2006](../methods/behrmann2006lower.md) | the coarser inclusion test of Herbreteau et al. 2016; a compiled search for more than about 10,000 states; the counts of Table 2 with the authors' own models |
| [Habeeb, Gupta and Prabhakar 2024](../methods/habeeb2024approximate.md) | joint bounds for the difference of two nearly equal networks; the gap only for inputs as close as the runs really are; other norms, to make $h$ smaller; nonlinear plants; the VCAS networks of Tables II and III |
| [Kloetzer and Belta 2008](../methods/kloetzer2008fully.md) | an entry in the comparison, which needs a closed loop in continuous time |
| [Symmetries](../guides/symmetry.md) | the translation-invariant abstraction for the other vehicle benchmarks (10 s against 424 s in the one case tried) |
| [Zamani et al. 2018](../methods/zamani2018symbolic.md) | the vehicle of Table 1 once its obstacles are known |
| [Yang and Ozay 2021](../methods/yang2021missing.md) | early packets used before their largest delay; a blind first input together with delays; losses with probabilities; targets that are reached for sure although the controller cannot tell when ("reached" without "known") |
| [Girard and Gössler 2020](../methods/girard2020safety.md) | reach goals with sequences of different lengths; the models with noise of 2015 and 2017; the examples of the tool QUEST |
| [Ait Si et al. 2026](../methods/aitsi2026specification.md) | a comparison column "tolerated extra disturbance"; models on a tilted grid |
| [Calbert et al. 2024](../methods/calbert2024memoryless.md) | feedbacks chosen separately for each cell; cells that are not boxes; the published version; rounding errors made while computing the boxes |
| [Pola et al. 2010](../methods/pola2010symbolic.md) | the journal version; a proven instead of an estimated numerical error; a shared benchmark with a delay |
| [Coppola et al. 2025](../methods/coppola2025existence.md) | systems with inputs; Coppola's thesis (TU Delft 2026); a check with the authors' code once it is public |

## Data-driven methods

| Method | Left to do |
|---|---|
| [Alanwar et al. 2023](../methods/alanwar2023datadriven.md) | a noise bound computed from the data alone; a known polynomial form together with derivative bounds |
| [Coppola, Peruffo and Mazo 2026](../methods/coppola2026datadriven.md) | the journal version and Coppola's thesis, for corrections |
| [Systems that change while they run](../guides/changing-systems.md) (core) | plans that change get one common safe end for all later models, a set per step is missing; an end date for certificates and plans (their room is not calculated yet); dates for monotone models and for bounds estimated from data; MATLAB |
| [Data read by a sensor with an error](../guides/data.md) | slope and disturbance bounds estimated from readings (Jin, Khajenejad and Yong 2022, eq. (17)); one error per reading when it serves as successor and next state; updates in a window around the new readings; the monitor of assumptions; a noisy entry in the comparison; the examples of the 2022 paper |
| [Devonport, Saoud and Arcak 2021](../methods/devonport2021symbolic.md) | guarantees for whole runs from sampled trajectories |
| [Hashimoto et al. 2022](../methods/hashimoto2022learning.md) | one Gaussian-process class instead of two (with Reed et al. 2025) |
| [Lützow et al. 2026](../methods/luetzow2026datadriven.md) | learned sets as the noise bound of the older grid methods; model structure by genetic programming; controller and sets together (Liu, Schürmann, Althoff 2023); the other sampled programs checked for a unique solution |
| [Samari, Zaker and Lavaei 2025](../methods/samari2025abstraction.md) | recordings with noise; systems whose input cannot cancel all nonlinear terms |
| [Samari, Nejati and Lavaei 2025](../methods/samari2025model.md) | the 25-state interconnected example once its matrices are available; the printed versions |

## Neural networks

| Method | Left to do |
|---|---|
| [Abate, Edwards and Giacobbe 2022](../methods/abate2022neural.md), [Edwards et al. 2023](../methods/edwards2023tradeoff.md) | the SpaceEx, PHAVer, Flow\* and dReal runs of both papers |
| [Abate et al. 2025](../methods/abate2025branching.md) | a search that starts from the known classes of a finite part (one formula of programs P25 to P27); a relation kind for models that ignore repeated observations (core change) |
| [Adams et al. 2022](../methods/adams2022formal.md) | tighter bounds for deep networks before a large run with five states; a cross-check with IntervalMDP.jl |
| [Majumdar et al. 2023](../methods/majumdar2023neural.md) | long training with large networks for the smallest errors of Table 3; grids too large to keep as a table |
| [Nadali et al. 2024](../methods/nadali2024transfer.md) | a shared benchmark with two systems |
| [Nadali et al. 2025](../methods/nadali2025stochastic.md) | the proof for the car with three and five states |
| [Reed et al. 2025](../methods/reed2025verification.md) | the paper's kernels and its trained controller for the 26-state example (not published) |
| [Yang et al. 2024](../methods/yang2024transition.md) | the journal version of 2025 with a magnetic levitation example; runs of the NNV toolbox |

## Random systems

| Method | Left to do |
|---|---|
| [Random systems](../guides/random-systems.md) (core) | exact landing probabilities for correlated noise cut off to a polytope; refinement of cells; systems without any input (core change) |
| [Finite random models](../guides/stochastic.md) (core) | costs and temporal logic for input vectors of models with own bounds, and costs with random modes; for numbered inputs, costs without a time limit and with a guarantee for the real system; the best cost among the most successful controllers |
| [Random modes](../guides/random-modes.md) (core) | refinement loops, relations with a distance $\varepsilon > 0$, different cells and dimensions per mode, input vectors with resets and without a time limit, no time limit for methods whose model cannot say where a run can stay (target bundles, target points without pilot samples), continuous time |
| [Guarantees](../guides/random-guarantees.md) (core) | chaining of the exact random relation; bounds rounded outward |
| [Continuous time](../guides/random-continuous-time.md) (core) | shared jumps whose rate depends on the state |
| [Badings et al. 2023, uncertain matrices](../methods/badings2023robust.md) | the AAAI version and the first author's thesis; the authors' program with PRISM for Figs. 7 and 11; joined goal cells; corners of input sets in very different units (core change) |
| [Badings et al. 2023, Kalman filter](../methods/badings2023correct.md) | the spacecraft, whose estimate jumps in four coordinates at once; a cost for waiting when there is no time limit; finite sets of inputs when the jumps depend on each other; the first author's thesis |
| [Coppola et al. 2024](../methods/coppola2024bundled.md) | Table I against the journal version; a rule that chooses good target points; nonlinear dynamics |
| [Dutreix and Coogan 2021](../methods/dutreix2021specification.md) | splitting cells when there are inputs (their 2022 paper with Huh); its results are not reproduced |
| [Gracia et al. 2023](../methods/gracia2025temporal.md) | the printed journal version |
| [Gracia et al. 2025](../methods/gracia2025efficient.md) | several interval sets per input; the four heated rooms (about 200 million transitions); bounds per group in the other methods with noise from samples |
| [Haesaert et al. 2017](../methods/haesaert2017verification.md) | a choice of how the noises of the two systems are coupled |
| [Jafarpour et al. 2025](../methods/jafarpour2025probabilistic.md) | Fig. 6 (its reference path is not printed); plans made with this bound from the start |
| [Mazouz et al. 2026](../methods/mazouz2026piecewise.md) | functions that need no grid: quadratic and polynomial $V$ with a mean in the shared certificate check; the inputs chosen together with $V$ (Mazouz et al. 2025); a factor $\kappa < 1$ in the search; more than about 1,000 cells; the authors' toolbox for the rows that are not reproduced |
| [Julius and Pappas 2009](../methods/julius2009approximations.md) | one matrix per mode for systems that switch at random; systems with inputs |
| [Lahijanian et al. 2015](../methods/lahijanian2015formal.md) | a cross-check with IMPaCT or IntervalMDP.jl |
| [Laurenti et al. 2021](../methods/laurenti2021formal.md) | temporal goals and targets at all times |
| [Lavaei et al. 2023](../methods/lavaei2023constructing.md) | the journal version; noise that is not simply added; a controller that runs without a simulator beside it |
| [Majumdar et al. 2024](../methods/majumdar2024symbolic.md) | the noise used to rule out that a run stays in one cell for ever; a run against the outside tools for the time columns |
| [Mathiesen et al. 2025](../methods/mathiesen2025scalable.md) | the cart-pole and Dubins car examples (need the authors' learned models); the other four systems of Nazeri et al. 2026; one joint bound for leaving the grid in any coordinate |
| [Nazeri et al. 2025](../methods/nazeri2025formal.md) | the proceedings version; the difference for the oscillator at high speeds; the authors' later versions (the tool DARSY, noisy samples, arXiv:2612.29810) |
| [Nazeri, Badings et al. 2026](../methods/nazeri2026learning.md) | controllers learned with SAC; the cart-pole, the quadcopters with 6 states and the crossroads; a path planner as guide; tubes for the other random methods |
| [Reed et al. 2023](../methods/reed2023promises.md) | why refining the cells gains less than the paper reports (its networks are not published) |
| [Rickard et al. 2023](../methods/rickard2023formal.md) | one controller for several goals; a model for two joined steps where the mode may jump in between; a small optimisation problem instead of the fixed formula for the input |
| [Schön et al. 2024](../methods/schoen2024bayesian.md) | the building with 7 states (a smaller model and correlated noise together); the comparison with Gaussian processes; a helper for goal regions that end on cell faces |
| [Skovbekk et al. 2023](../methods/skovbekk2023formal.md) | the journal version; the learned example (data not published); joined cells for systems with inputs |
| [Skovbekk et al. 2025](../methods/skovbekk2025formal.md) | the Dubins car example |
| [Soudjani and Abate 2013](../methods/soudjani2013adaptive.md) | a grid of its own for each random mode (Fig. 6.7 (b), (d)); a cross-check with AMYTISS |
| [van Huijgevoort and Haesaert 2022](../methods/vanhuijgevoort2020similarity.md) | the journal version; relations with several layers (their 2021 paper); a check for goals given as a list of cells (core change) |
| [Zamani et al. 2014](../methods/zamani2014symbolic.md) | controllers that react to the real state; random jumps |

## Networks of systems

| Method | Left to do |
|---|---|
| [Contracts](../guides/composition.md) | promises written in temporal logic; promises with a time limit in continuous time; promises that hold again after a neighbour's fault |
| [Ghasemi et al. 2020](../methods/ghasemi2020compositional.md) | Case Studies 1, 2 and 4 of the 2024 version; richer controllers per part |
| [Kim et al. 2018](../methods/kim2018abstractions.md) | the two examples of the HSCC 2018 paper; the lunar lander of 2019; the decision-diagram store for other grid methods whose tables do not fit in memory |
| [Lavaei et al. 2021](../methods/lavaei2021compositional.md) | finite models of networks with more than about five parts; goals without a time limit for more than about two; the journal version |
| [Samari et al. 2026](../methods/samari2026smallgain.md) | the comparison with Swikir and Zamani 2019 on their ring of rooms; the journal version |
| [Swikir and Zamani 2019](../methods/swikir2019compositional.md), [Saoud et al. 2021](../methods/saoud2021compositional.md) | long comparison runs of the two new networks; the journal versions |
| [Apaza-Perez and Girard 2021](../methods/apazaperez2021compositional.md) | couplings that are not linear; neighbours that move during a step; promises that hold again after a neighbour's fault |
| [Eqtami and Girard 2019](../methods/eqtami2019quantitative.md) | promises of other shapes than those listed; negotiated promises (`majumdar2020assume`); models of the parts learned from data |
| [Saoud, Girard and Fribourg 2021 (TAC)](../methods/saoud2021contract.md) | parts with different sampling periods and goals between the samples in the library function; a model of how the neighbours move that a controller reads |
| [Promises with a probability](../methods/lavaei2023compositional.md) | goals for ever; noise laws known only from samples; better numbers from neighbours that are described by more than one box; read Hampus and Nyberg 2026 (A Theory of Probabilistic Contracts) in full |
| [Controllers that see only noisy readings](../guides/noisy-readings.md) | a cost for waiting when there is no time limit; sensors known only from data; errors that depend on earlier errors; drawing one of several plans at random; a sensor whose unknown quality stays the same for the whole run |
| [Gleizer and Mazo 2021](../methods/gleizer2021computing.md) | lengthen only the strings on the best cycle, as their journal version does (more columns with three states); disturbances; several loops on one network |

## Model reduction

| Method | Left to do |
|---|---|
| [Besselink et al. 2012](../methods/besselink2012model.md) | the three papers behind the thesis |
| [Kawano et al. 2020](../methods/kawano2020datadriven.md) | deleted states of nonlinear plants in the comparison |
| [Niu et al. 2026](../methods/niu2026approximate.md) | disturbances, sampled inputs and nonlinear outputs; planning on the small model with the grid methods; a comparison task for following an output in continuous time |
| [Reis and Virnik 2009](../methods/reis2009positivity.md) | first states other than zero; a comparison entry with a positive system |
