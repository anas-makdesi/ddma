# Chaining relations

Many pipelines go through a middle system: a plant $T_c$, a simpler model $T_m$ (a reduced
model, a data-driven system, a sampled system) and a finite abstraction $T_a$. Each step has
its own relation. This page says what the whole chain guarantees when the two relations are
of the same kind and when they are of different kinds, with the source for each answer. The
code follows this page: {func}`ddma.core.compose` builds the composed record when a rule
below applies and **refuses** every other chain (it raises {class}`ddma.core.ChainError`
with the reason).

Notation as on the [Concepts](concepts.md) page: relations are (concrete, abstract) pairs;
the *inner* step relates $T_c$ and $T_m$, the *outer* step $T_m$ and $T_a$; "left" is the
system on the left of the relation's symbol.

## The middle system must be one system

A chain needs the same $T_m$ in both steps. With $x^+ = 0.5x + u$ in the first step and
$x^+ = 2x + u$ in the second, two true steps ("each system is simulated by itself") would give the
false statement that the first system is simulated by the second: from $x = 1$ with $u = 0$ the
outputs are $0.5$ and $2$. So {func}`ddma.core.compose` accepts only one middle system, and refuses
anything else, also with `strict=False`; the error names the parts that differ. Two records are one
system when

- they are the same object (the safe way: build the middle system once and use it in both steps), or
- they have the same class and all their parts agree: sets, matrices, numbers, name, and the
  systems inside them (the modes of a switched or piecewise system, the system under a step
  counter). Labels such as `state_names` do not count.

**Functions, learned models and noise laws are compared as objects**, because equality of two formulas cannot
be decided. A nonlinear system whose formula is written down twice therefore counts as two systems;
so does a linear system written down twice when its outputs are $Cx$ with $C \neq I$. A system with unknown dynamics
({class}`ddma.core.UnknownSystem`) is known by its name: two records with the same name and
sets are taken for the same plant, and records without a name only for themselves. In a system class
of your own, keep what the dynamics depend on in fields of the dataclass; private attributes are
taken for caches and not compared.

## Three possible answers

1. **One relation.** The two relations compose into one relation of the same kind between
   $T_c$ and $T_a$. Everything that kind transfers then transfers along the chain.
2. **A chained guarantee.** The relations do not compose into one, but a controller of $T_a$
   still refines, step by step, to a controller of $T_c$, under stated conditions. The
   record has no relation, and one guarantee ({class}`ddma.core.ChainTransfer`) that says
   what transfers and under which conditions.
3. **No known rule.** No result we know of says what the chain transfers (this is an open
   question, not a proof that nothing transfers). ddma refuses the chain.

For random systems there is a second way: read each relation as a distance over a whole run and add the distances up
({func}`ddma.core.chain_distances`, {doc}`/guides/random-distance`). It also covers pairs without a relation.

## Same kind

| kind (left) | composes? | precision of the chain | source | in code |
|---|---|---|---|---|
| alternating simulation (abstract) | yes | $\varepsilon_1 + \varepsilon_2$ (one metric with the triangle inequality) | Tabuada 2009, Prop. 4.23 ([R-0003](../theory/R-0003.md)); the sum of the precisions is **[elementary]** (proof of Prop. 4.23 with the triangle inequality; cf. Prop. 11.10) | yes |
| alternating simulation (concrete, lower abstraction) | yes | exact only | Tabuada 2009, Prop. 4.23 with the roles swapped | no (refused for now) |
| simulation (concrete), also bisimulation | yes | $\varepsilon_1 + \varepsilon_2$ (one metric) | Tabuada 2009, Sec. 9.1, p. 148, stated without proof ([R-0055](../theory/R-0055.md)) | yes |
| feedback refinement (concrete) | yes | exact | Reissig et al. 2017, Prop. V.3(b) ([R-0055](../theory/R-0055.md)) | yes |
| upper alternating simulation, ASUAS (abstract) | yes, if $U_1 \subseteq U_2$ or $U_3 \subseteq U_2$ (ordered, compact input sets) | $\varepsilon_1 + \varepsilon_2$ | Saoud et al. 2026, Prop. 1 ([R-0009](../theory/R-0009.md)) | no (relations of this kind cannot be built yet) |
| stochastic simulation (abstract) | yes | $(\varepsilon_a + \varepsilon_b, \delta_a + \delta_b)$ | Haesaert et al. 2017, Thm. 5, arXiv numbering ([R-0055](../theory/R-0055.md), [R-0096](../theory/R-0096.md)) | yes |
| probabilistic alternating simulation (abstract) | not stated in the source | exact | open | no (refused, with every other kind too) |
| PAC alternating simulation (abstract), holds for most states of a cell | no known rule | the first move out of the middle system would need the state's law in the middle cells ([R-0097](../theory/R-0097.md)) | open | no (refused, with every other kind too) |
| behaviour inclusion (concrete) | yes | $\varepsilon_1 + \varepsilon_2$ (one metric with the triangle inequality); exact stays exact | inclusion of sets is transitive; the sum by the triangle inequality of the distance between signals, Girard and Pappas 2007 (TAC), Prop. 4.3 **[elementary]** ([R-0059](../theory/R-0059.md)) | yes |
| upper simulation (concrete) | yes **[elementary]** (ordering plus additive $\varepsilon$, as in the proof of Saoud et al. 2026, Prop. 1) | $\varepsilon_1 + \varepsilon_2$ | not stated in the source; Saoud et al. 2026 use Def. 4 only as a proof tool | no (relations of this kind cannot be built yet) |
| energy similarity (concrete) | yes | weights as in {meth}`EnergyBound.then <ddma.core.EnergyBound.then>`; $\delta$ is at least 3 times the sum of the two. When the middle system has a disturbance, $\eta$ of the inner and $\mu$ of the outer step must be known | Pirastehzad et al. 2024, Prop. 1 (2) and its proof ([R-0164](../theory/R-0164.md)) | yes |
| energy abstraction (abstract) | no known rule | the gain of the middle controller, an interface, need not respect $\rho$; its part that reads the states of the abstraction is an added input whose energy the bounds do not limit; no term cancels the middle disturbance | open ([R-0164](../theory/R-0164.md)) | refused |
| simulation function (abstract) | **no known rule** in general | | see below | refused |

Two simulation functions (Girard and Pappas 2009) do not chain by a known rule: the bound of
the inner step needs the middle input to stay small ($\|v\|_\infty \le \nu$), but the middle
input is the outer interface, a feedback of the states with no bound of its own. When the
abstract states stay bounded and the interface is linear (their Thm. 2), the proof of their
Thm. 1 gives a bound on the middle input, so this case likely chains with the sum of the two
output bounds; that is a candidate result, not yet written or reviewed (open, recorded in
R-0054). Continuous-time to continuous-time abstraction steps therefore chain with a finite
step after them (third row below), but not yet with each other.

## Different kinds

| inner step (concrete to middle) | outer step (middle to abstract) | answer | conditions | source |
|---|---|---|---|---|
| feedback refinement | alternating simulation (abstract left) | controllers refine | the middle specification is about the middle outputs and is linked to the concrete specification through the feedback refinement relation (as in Reissig et al. 2017, Def. VI.2); tightened by the precision of the alternating simulation; the abstract controller may stop (see below) | new, reviewed (R-0054, Theorem A), built from Reissig et al. 2017, Thm. V.4/VI.3 and Tabuada 2009, Prop. 8.7 (Prop. 11.10 for approximate relations) |
| alternating simulation (abstract left) | feedback refinement | controllers refine | the specification of the abstraction, read on the middle system, must be a statement about the middle outputs only (the alternating simulation carries outputs, not states, to the plant); tightened by the precision; the abstract controller may stop (see below) | new, reviewed (R-0054, Theorem B) |
| simulation function (continuous time) | feedback refinement or alternating simulation, on the sampled middle system | controllers refine **at sampling instants only** | middle inputs bounded by $\nu$; a middle initial state with $V \le v_0$ from which the finite controller works; the abstract controller may stop (the guarantee then holds up to the sample at which it stops); the middle system is forward complete and integrated exactly inside the controller; the interface values must be admissible concrete inputs; outputs tightened by $\max(v_0, \gamma(\nu))$ (plus the precision of an approximate outer step, in the same norm); the controller runs the middle system as memory and holds the finite controller's input over each period | the glue is published with a continuous-time outer step (Fainekos et al. 2009, Thm. 16, 30; Girard and Pappas 2009, Thm. 1 and Sec. 1); with a sampled outer step new, reviewed (R-0054, Theorem C) |
| simulation, **two-sided** (for example the approximate bisimulation of a reduced model with shared inputs), **deterministic concrete system** | feedback refinement or alternating simulation | controllers refine | for a deterministic concrete system the reverse simulation is an alternating simulation (Tabuada 2009, Sec. 4.3, p. 41), then the first two rows or Prop. 4.23 apply; the concrete controller runs a copy of the middle system | new, reviewed (R-0054, Theorem D) |
| simulation, one-sided, or with a nondeterministic (disturbed) concrete system | feedback refinement or alternating simulation | no known rule | a simulation alone transfers verification; for control use a simulation function and interface (third row) or the reduced model as controller memory (R-0030, R-0036, R-0038) | open |
| simulation (exact or approximate) | behaviour inclusion | behaviour inclusion **[elementary]** | Tabuada 2009, Prop. 4.9 (approximate: R-0060), then inclusion of sets (approximate: precisions add by the triangle inequality, as for two behaviour-inclusion steps above) | first turn the simulation step into a behaviour-inclusion step with {func}`ddma.core.as_behaviour_inclusion`, then {func}`ddma.core.compose` |
| feedback refinement or alternating simulation | simulation function | no known rule | the inner step relates sampled transitions with inputs held over a period, while the outer interface needs middle inputs that vary continuously | open (R-0054) |
| any other step that transfers verification only (upper simulation, behaviour inclusion) | a step that transfers control only | no known rule | the two steps transfer different kinds of answers | open |
| upper alternating simulation | any other kind | no known rule | Saoud et al. 2026 define controllers through the same relation (Sec. II-B), so a controller refined through another kind need not be one of theirs | open (R-0054) |
| stochastic simulation | a deterministic kind | no known rule | would need $(0, 0)$-stochastic simulation of Dirac kernels to be simulation, an open question (R-0021) | open |
| a lower abstraction (concrete on the left, negative answers) | a control step | no known rule | a "no controller exists" answer and a "this controller works" answer have no known combination | open |

In a special case the first row collapses to one relation: when the feedback refinement
relation is the graph of a quantizer whose outputs are taken as the middle outputs, it is
also an alternating simulation (Concepts page, **[elementary]**) and Prop. 4.23 composes the
two; the rows above are the general statements.

A theorem of the "controllers refine" rows does not give one relation between $T_c$ and
$T_a$, so {func}`ddma.core.refine` cannot refine through the chained record in one call yet;
refine through each step in turn (a two-step refinement is planned).

## Method records checked against these rules

The methods whose records are two steps (final-pass check FP-6, 2026-12-12):

| method | steps | chains? |
|---|---|---|
| network aggregation (`ddma.compositional.aggregation.reach`) | sampled projection (alternating simulation, R-0053) then grid (feedback refinement) | yes, rule "alternating simulation, then feedback refinement" (R-0054, Theorem B); both steps share the middle record. Since R-0057 the rule also covers controllers that stop, such as the run's reach-avoid controller, which stops at the target; the run's own guarantee still cites its own argument (same conclusion) |
| control through a reduced model (`ddma.reduced_control.bt.k*`, measured variants, `ddma.hierarchical_control.invariant.k*.measured`) | reduction (finite-horizon alternating simulation, per-step one-sided error range, R-0036 / R-0038) then grid (feedback refinement) | not in code: the middle records differ (step counter, start set, grid box), so `compose` refuses them. Mathematically the chain rule now reaches them (R-0057: a controller that stops at the horizon, a per-step error range as output condition, a middle system cut to the grid's box and carrying a step counter) and gives the same conclusion as R-0036 / R-0038, Theorem 1, which the controllers keep citing |

### Controllers that stop

A reach-avoid controller stops at the target, and a finite-horizon controller stops at the
horizon: their closed-loop runs are finite. The first four rows of the table above then read specifications as sets
of finite or infinite runs and ask that every **maximal** closed-loop run (infinite, or ending
where the controller stops) meets them. The refined controller stops exactly when the abstract
controller stops, and each of its maximal runs is related, step by step, to a maximal run of
the abstract closed loop. For one feedback refinement step this is Reissig et al. 2017
(Thm. V.4, VI.3, which allow blocking); for one alternating simulation step, on systems
without outputs and initial sets, it is `calbert2026characterizing` (arXiv v2, Cor. 3.20 in its HTML numbering); for ddma's
setting and for chains of several steps it is R-0057 (new, reviewed; statement and proof are
not public yet). The controller's memory must be able to follow every move of the plant. What happens after the stop is covered only for specifications that stay
true however the run continues ("the target was reached", "the outputs were in the set up to
step N").

## Example

A reduced model $\Sigma'$ of a plant $\Sigma$ with a simulation function and interface
(Girard and Pappas 2009), then a grid abstraction of the reduced model sampled every
$\tau$ seconds with a feedback refinement relation. The chain is the third row: a grid
controller that keeps the reduced model's outputs at the sampling instants at distance
more than $\max(v_0, \gamma(\nu))$ from the unsafe set refines to a plant controller that
keeps the plant outputs safe at the sampling instants. Between samples the plant output stays
within $\max(v_0, \gamma(\nu))$ of the reduced model's output, but the grid step says nothing
about the reduced model between samples.

If the reduced model was instead obtained by balanced truncation with an error bound
(approximate bisimulation with shared inputs, a two-sided `simulation` step), the chain with
the grid is accepted when the plant is deterministic (fourth row: the plant controller runs a
copy of the reduced model), and refused when the plant has a disturbance.
