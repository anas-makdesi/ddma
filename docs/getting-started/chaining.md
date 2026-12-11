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

## Three possible answers

1. **One relation.** The two relations compose into one relation of the same kind between
   $T_c$ and $T_a$. Everything that kind transfers then transfers along the chain.
2. **A chained guarantee.** The relations do not compose into one, but a controller of $T_a$
   still refines, step by step, to a controller of $T_c$, under stated conditions. The
   record has no relation, and one guarantee ({class}`ddma.core.ChainTransfer`) that says
   what transfers and under which conditions.
3. **Nothing.** No known result says what the chain transfers. ddma refuses the chain.

## Same kind

| kind (left) | composes? | precision of the chain | source | in code |
|---|---|---|---|---|
| alternating simulation (abstract) | yes | $\varepsilon_1 + \varepsilon_2$ (one metric) | Tabuada 2009, Prop. 4.23; Sec. 9.1 for the precisions ([R-0003](../theory/R-0003.md)) | yes |
| alternating simulation (concrete, lower abstraction) | yes | exact only | Tabuada 2009, Prop. 4.23 with the roles swapped | no (refused for now) |
| simulation (concrete), also bisimulation | yes | $\varepsilon_1 + \varepsilon_2$ (one metric) | Tabuada 2009, Sec. 9.1, p. 148 ([R-0055](../theory/R-0055.md)) | yes |
| feedback refinement (concrete) | yes | exact | Reissig et al. 2017, Prop. V.3(b) ([R-0055](../theory/R-0055.md)) | yes |
| upper alternating simulation, ASUAS (abstract) | yes, if $U_1 \subseteq U_2$ or $U_3 \subseteq U_2$ (ordered, compact input sets) | $\varepsilon_1 + \varepsilon_2$ | Saoud et al. 2026, Prop. 1 ([R-0009](../theory/R-0009.md)) | no (relations of this kind cannot be built yet) |
| stochastic simulation (abstract) | yes | $(\varepsilon_a + \varepsilon_b, \delta_a + \delta_b)$ | Haesaert et al. 2017, Thm. 5, arXiv numbering ([R-0055](../theory/R-0055.md)) | no (stochastic relations cannot be built yet) |
| behaviour inclusion (concrete) | yes | exact | inclusion of sets is transitive **[elementary]** | no (relations of this kind cannot be built yet) |
| upper simulation (concrete) | not stated in the source | | Saoud et al. 2026 use it only as a proof tool (Def. 4) | no |
| simulation function (abstract) | **no known rule** | | see below | refused |

Two simulation functions (Girard and Pappas 2009) do not chain by a known rule: the bound of
the inner step needs the middle input to stay small ($\|v\|_\infty \le \nu$), but the middle
input is the outer interface, a feedback of the states with no bound of its own. This is an
open question (recorded in R-0054).

## Different kinds

| inner step (concrete to middle) | outer step (middle to abstract) | answer | conditions | source |
|---|---|---|---|---|
| feedback refinement | alternating simulation (abstract left) | controllers refine | the middle specification is about the middle outputs and is linked to the concrete specification through the feedback refinement relation (as in Reissig et al. 2017, Def. VI.2); tightened by the precision of the alternating simulation; the abstract controller never blocks | new, unproven (R-0054, Theorem A), built from Reissig et al. 2017, Thm. V.4/VI.3 and Tabuada 2009, Prop. 8.7 |
| alternating simulation (abstract left) | feedback refinement | controllers refine | the specification of the abstraction, read on the middle system, must be a statement about the middle outputs only (the alternating simulation carries outputs, not states, to the plant); tightened by the precision; the abstract controller never blocks | new, unproven (R-0054, Theorem B) |
| simulation function (continuous time) | feedback refinement or alternating simulation, on the sampled middle system | controllers refine **at sampling instants only** | middle inputs bounded by $\nu$, initial pairs with $V \le v_0$; outputs tightened by $\max(v_0, \gamma(\nu))$ (plus the precision of an approximate outer step); the controller runs the middle system as memory and holds the finite controller's input over each period | new, unproven (R-0054, Theorem C), built from Girard and Pappas 2009, Thm. 1 |
| feedback refinement or alternating simulation | simulation function | nothing | the outer interface produces middle inputs that are not inputs of the inner finite step and change continuously | R-0054 (open) |
| simulation (for example the approximate bisimulation of a reduced model with shared inputs) | feedback refinement or alternating simulation | nothing | a simulation transfers verification only, so no controller refines through it; for control use a simulation function and interface (third row) or the reduced model as controller memory (R-0030, R-0036, R-0038) | |
| a step that transfers verification only (simulation, upper simulation, behaviour inclusion) | a step that transfers control only | nothing | the two steps transfer different kinds of answers | definitions (Concepts, *Summary of directions*) |
| upper alternating simulation | any other kind | nothing known | Saoud et al. 2026 define controllers through the same relation (Sec. II-B), so a controller refined through another kind need not be one of theirs | R-0054 (open) |
| stochastic simulation | a deterministic kind | nothing known | would need $(0, 0)$-stochastic simulation of Dirac kernels to be simulation, an open question (R-0021) | |
| a lower abstraction (concrete on the left, negative answers) | a control step | nothing | a "no controller exists" answer and a "this controller works" answer do not combine | definitions |

A theorem of the "controllers refine" rows does not give one relation between $T_c$ and
$T_a$, so {func}`ddma.core.refine` cannot refine through the chained record in one call yet;
refine through each step in turn (a two-step refinement is planned).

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
(approximate bisimulation with shared inputs, a `simulation` step), the chain with the grid
is refused (fifth row).
