# Modes, products and interconnection in the core

Core change 3 of the wave-6 architecture review: the core gets product sets, systems with
modes, and networks of systems, so that hybrid and switched systems, compositional methods
and controllers that see only measurements can be stated with core records instead of
private classes. This page is the design; it says what is built, where each piece comes
from, and where the parts that are *not* built yet will go. No computed result of any
method changes.

## What is built

| object | class | source | what it is |
|---|---|---|---|
| $X_1 \times \dots \times X_N$ | {class}`~ddma.core.ProductSet`, {func}`~ddma.core.product` | Tabuada 2009 (`tabuada2009verification`), Def. 1.6 ($X_a \times X_b$, $U_a \times U_b$) and Sec. 6.1 ($U = C \times D$, as a paradigm) | a set; offers each capability all its factors offer |
| $m \in \mathcal{M}$ | {class}`~ddma.core.Modes` | Girard, Pola and Tabuada 2010 (`girard2010approximately`), Def. 2.1 (there $p \in P$) | a finite, numbered, optionally named mode set (an `IndexSet`) |
| $x^+ = f_m(x, u_c, w_c)$ | {class}`~ddma.core.SwitchedSystem` | `girard2010approximately`, Def. 2.1 and the sampled system $T_{\tau_s}(\Sigma)$ of Sec. 4 (the mode is the label of a transition) | one system per mode; the mode is chosen by the controller ($U = \mathcal{M} \times U_c$) or by the environment ($W = \mathcal{M} \times W_c$) |
| $x^+ = f_m(x, u, w)$, $m$ the region of $x$ | {class}`~ddma.core.PiecewiseSystem` | Belta, Yordanov and Aydin Gol 2017 (`belta2017formal`), Def. 6.2 (fixed affine $f_m$; Def. 6.1 has uncertain parameters per region), Sec. 6.1 (mode Out); any $f_m$ and continuous time are ddma's generalisation | one system and one region per mode; the mode is fixed by the state (first region that holds it, or a given `mode_of`); a state in no region stays |
| network of systems | {func}`~ddma.core.interconnect`, {class}`~ddma.core.Network`, {class}`~ddma.core.LinearCoupling` | `tabuada2009verification`, Def. 1.6; Reissig, Weber and Rungger 2017 (`reissig2017feedback`), Def. III.2, III.3 (wiring, Moore condition); Zamani and Arcak 2018 (`zamani2018compositional`), Def. 4.1 | components wired by static couplings; `Network.system` is an ordinary `DiscreteTimeSystem` or `ContinuousTimeSystem` on the product of the component state sets |

### Product sets

A product promises membership and offers the capabilities that all its factors offer:
`Euclidean` (dimension = sum), `BoxBounded` (hull = product of hulls, exact for boxes),
`SupportFunction` ($h(d) = \sum_i h_{X_i}(d_i)$, elementary), `Sampleable` (factors
sampled independently) and `Enumerable` (C order, last factor fastest).

**Element layout** (ddma convention). If every factor is Euclidean, an element is one
vector, the factors' coordinates in factor order, and a batch is an array of rows. This is
the layout every ddma kernel reads, so a product of boxes is a valid state set of any
point system and of any method that only needs `contains`, `dim`, `box_hull` or `sample`.
Otherwise (a factor of modes or cell indices), an element is a tuple with one entry per
factor and a batch is a tuple of per-factor batches. `split` and `join` convert between an
element and its parts. Products are not flattened: a product of products keeps its
structure, so a network of networks can still name its parts.

### Modes and switched systems

Girard, Pola and Tabuada 2010 sample a switched system $\Sigma = (\mathbb{R}^n, P,
\mathcal{P}, F)$ with period $\tau_s$, switching only at the sampling instants and the mode
held over one period; their $T_{\tau_s}(\Sigma)$ has the modes as transition labels
($L_1 = P$, Sec. 4). ddma therefore treats a mode chosen by the controller as part of the
control input, $U = \mathcal{M} \times U_c$ (just $\mathcal{M}$ when there is no other
input, as in the source). A mode the controller cannot choose is part of the disturbance,
$W = \mathcal{M} \times W_c$. This is a modelling choice of ddma, following the concurrent
paradigm $U = C \times D$ (control part, adversarial part) that Tabuada 2009, Sec. 6.1
describes; the book itself then models disturbances implicitly by nondeterminism. In this
model the controller picks its input without knowing the mode of that step; if it does
observe the mode, the model is conservative. `SwitchedSystem.discretize` samples each mode
with its own `discretize` (numerical, as for single systems).

ddma writes a mode as $m \in \mathcal{M}$, numbered from 0, because $p \in P$ already names
input cells in the notation table.

Benchmark entries often write a switched system as one system whose finite input set lists
the modes (so that methods for point systems with finite inputs run on it).
`SwitchedSystem.from_inputs(system, inputs)` reads such a system as a switched system: mode
$m$ is `system` with its input held at the $m$-th value (`HeldInput`), with the same values.
The switched lattice models (`ddma.methods.switched_symbolic`) build from a `SwitchedSystem`
this way; `ddma.benchmarks.dcdc_boost.switched_system()` gives the converter directly with its
two affine modes.

Modes fixed by the state are a {class}`~ddma.core.PiecewiseSystem`: a region per mode, the
mode of a state is the region that holds it (on a shared boundary the lowest mode number, or
what `mode_of` says), and a state in no region stays (the mode Out with trivial dynamics of
`belta2017formal`, Sec. 6.1; the book takes regions open and ignores their boundaries,
Sec. 6.3, but a record must give every state of the domain one mode, so give closed regions).
`ddma.methods.pwa_control.PWASystem.to_system()` is the piecewise-affine system of Yordanov et
al. 2012 as this record, with the same steps.

### Networks

Components have point dynamics $x_i^+ = f_i(x_i, u_i, w_i)$ (or vector fields) and numeric
inputs, and must be Moore: the output is $y_i = H_i(x_i)$ (a `LinearSystem` with
$D \neq 0$ and a `SwitchedSystem`, whose input is a pair, are refused). Two static couplings give the inputs
from the outputs and the external signals, the control input $u_e \in U_e$ and the
disturbance $w_e \in W_e$ (in code `v` and `d`):

$$
u = (u_1, \dots, u_N) = \alpha(y, u_e), \qquad w = (w_1, \dots, w_N) = \beta(y, w_e).
$$

The composed system has state $x = (x_1, \dots, x_N)$,
$x_i^+ = f_i(x_i, \alpha_i(y, u_e), \beta_i(y, w_e))$ and, by default, the output
$(H_1(x_1), \dots, H_N(x_N))$.

How it relates to Tabuada's composition (Def. 1.6, two systems, repeated for more)
[elementary]: counting each component's disturbance among its inputs, the network has the
same state transitions as the composition with
$I = \{(x, u, w) : \exists u_e, w_e,\ u = \alpha(y, u_e),\ w = \beta(y, w_e)\}$, but its
transitions are labelled by $(u_e, w_e)$ instead of $(u, w)$. The two are the same system
when $\alpha(y, \cdot)$ and $\beta(y, \cdot)$ are one-to-one. With the default couplings
($u = u_e$, $w = w_e$) and the default output it is Tabuada's product
$S_1 \times \dots \times S_N$ (trivial relation; behaviours are all pairs of behaviours, his
Eq. (1.20)), with disturbances as labels. `reads="state"` lets couplings read states, the
state synchronisation that Tabuada's relation allows (p. 20). ddma does not check that a
coupling value lies in the component's input set, which Tabuada's transitions require.

Because every component is Moore, no wiring has a delay-free loop: Reissig et al. 2017,
Def. III.3 require one system of a closed loop to be Moore for this reason, and add a
non-blocking condition (Z) that ddma's point systems meet because their successors are
never empty. `Network.system` is an ordinary system record, so every method that takes a
system runs on a network unchanged.

Uncertainty: the external disturbance keeps the components' laws when every component with
a disturbance has one (sampled independently, a modelling choice of ddma); a component with
measurement noise is refused, so the noise is not lost silently: model it with a coupling.

The test `test_network_agrees_with_zamani_arcak_interconnection` checks that the core
network with $w = M [h_{21}(x_1); \dots; h_{2N}(x_N)]$ (component outputs $H_i = h_{2i}$,
their internal input carried on ddma's $w$) is the system that
`ddma.methods.compositional.interconnect` builds from Zamani and Arcak 2018, Def. 4.1.

## What the records do not claim

A network record says how the composed system moves. It does **not** say that relations
between components and their abstractions carry over to the network. Tabuada 2009 states,
without proof or citation, that simulation relations commute with composition when the
interconnection relation is transformed suitably (Sec. 4.4; Ch. 8 and 11 touch on this),
and proves one composition result, Prop. 6.3 ($S_a \times_I S_b \preceq_S S_b$ when the
outputs agree on $\pi_X(I)$). For coupled components the known results need extra
conditions, for example dissipativity-type inequalities (`zamani2018compositional`,
Thm. 4.2) or assume-guarantee contracts (next section). Rules for other relation kinds will come one
at a time, each with its source, as a rule that combines component records into a network
record. Until then, a method that abstracts a network component by component keeps its own
guarantee.

## Contracts between components

A **contract** $C_i = (A_i, G_i)$ of component $i$ says what it assumes about what it
receives at each step, $r_i(k) = (u_i(k), w_i(k)) \in A_i$, and what it guarantees about the
signal the couplings read from it, $z_i(k) \in G_i$ (its output, or its state when the
network reads states). ddma reads a contract **step by step** (decided with Anas, 16 Dec
2026): for every run and every $K$, if $r_i(k) \in A_i$ for all $k < K$, then $z_i(k) \in G_i$
for all $k \le K$; in particular $z_i(0) \in G_i$. This is the strong satisfaction of
Saoud, Girard and Fribourg 2018 (`saoud2018composition`, Def. 5).

**Why step by step.** The TAC 2024 cruise-control specification (39) is printed as "if the
leader's speed stays in its bounds at every step, the follower stays in its bounds at every
step". That reading follows from the step-by-step one, and the two agree when every run of
the component can be continued while its inputs stay inside the assumption. They differ
when a part can block, for example a controller defined only on its winning domain. Take two
zones that each promise to stay in $[-1, 1]$ if the other does: under the "for ever"
reading both may jump out together and each still keeps its promise on paper, because the
other has already broken its assumption. The step-by-step reading rules this out (new,
reviewed, R-0080, with the counterexample). The safety controllers ddma builds give the
step-by-step reading, so (39) is satisfied in this stronger sense.

**Composition rule** ([R-0079](../theory/R-0079.md), published: `saoud2018composition`,
Thm. 1, Thm. 2; general couplings, nesting and the checks are [elementary]). In discrete
time, with Moore components and static couplings $r_i = c_i(z, e)$, if every component
satisfies its contract and

$$\forall z \in G_1 \times \dots \times G_N,\ \forall e \in E:\quad c_i(z, e) \in A_i \text{ for every } i,$$

then every run whose external signals stay in $E$ keeps every $z_i$ in $G_i$, and the network
satisfies the contract $(E, G_1 \times \dots \times G_N)$ itself, so networks nest.

```python
from ddma.core import Box, Contract, LinearCoupling, LinearSystem, interconnect


def zone(a, c):  # x+ = a x + c x_other + 0.1 w, local controller inside a
    return LinearSystem(
        [[a]],
        [[0.0]],
        input_space=Box([0], [0]),
        state_space=Box([-2], [2]),
        E=[[c, 0.1]],
        disturbance=Box([-1, -0.4], [1, 0.4]),
        initial=Box([-1], [1]),
    )


received = Box([-1, -0.4], [1, 0.4])  # other zone in [-1, 1], weather in [-0.4, 0.4]
net = interconnect(
    [zone(0.7, -0.25), zone(0.5, 0.05)],
    names=["zone1", "zone2"],
    reads="state",
    disturbance_coupling=LinearCoupling(
        F_y=[[0, 1], [0, 0], [1, 0], [0, 0]], F_v=[[0, 0], [1, 0], [0, 0], [0, 1]]
    ),
    disturbance=Box([-0.4, -0.4], [0.4, 0.4]),
    contracts={
        "zone1": Contract(Box([-1], [1]), disturbances=received),
        "zone2": Contract(Box([-1], [1]), disturbances=received),
    },
)
report = net.check_contracts()
report.proven  # True: both zones stay in [-1, 1] for ever
report.guarantee  # claim ContractsKept, published (R-0079)
```

What is checked, and how:

| check | exact (proven) | otherwise |
|---|---|---|
| compatibility (the condition above) | `LinearCoupling` with boxes: interval arithmetic | any other coupling: samples, corners included (finds violations, proves nothing) |
| a component satisfies its contract | an invariant box $I$ (`Contract.invariant`; $G$ itself when the network reads states) with $X_0 \subseteq I$, $H(I) \subseteq G$ and one step from $I$ under $A$ inside $I$, through the component's `successor_box` with its disturbance set replaced by the assumed one | no `successor_box` or no invariant: samples |

The report carries a guarantee only when every check is proven. `falsify_contracts`
simulates the network with external signals in $E$ and returns the first violation, a test
of the conclusion. Floating-point rounding is not directed, as in ddma's other box
computations.

Not covered: continuous time (refused here; the circular argument needs extra conditions, which
{mod}`ddma.methods.continuous_contracts` checks, see
{doc}`../methods/saoud2021assume`), contracts on whole signals (time windows,
temporal logic), probabilistic contracts (wave 6), and synthesis of controllers that enforce
a contract on a network (the method of `saoud2021contract`, not built).

## Where the rest goes (room left, not built)

| need | where it goes | source to start from |
|---|---|---|
| one system taken apart into pieces (sums, nonlinear functions) that are abstracted one by one and connected | built: {mod}`ddma.methods.modular_abstraction` ([method page](../methods/kim2018abstractions.md)); its modules are maps between numbers, not `ddma.core` systems with outputs, so a `Network` is not read directly | `kim2018abstractions`, Defs. 1 to 7 |
| hybrid automata: mode in the state, guards, resets, invariants | **built** (24 Dec 2026): {class}`~ddma.core.HybridSystem`, see [Hybrid systems](hybrid.md); its state set is {class}`~ddma.core.ModeRegions`, pairs of a mode and a point, so that modes may have different numbers of coordinates | `tabuada2009verification`, Def. 7.3; Henzinger 1996 (`henzinger1996theory`) |
| discrete-time step semantics of a hybrid automaton (jump then flow, or flow then jump) | **built**: {class}`~ddma.core.StepRule`, both orders, jump then flow by default (Anas, 24 Dec 2026) | new (R-0181) |
| dwell-time switching (mode and time since the last switch in the state) | the hybrid record above with a counter; today inside `ddma.methods.switched_symbolic` | `girard2010approximately`, Thm. 4.2 |
| timed automata | built outside the core: {mod}`ddma.methods.timed_automata` puts timed automata side by side with common events ({func}`~ddma.methods.timed_automata.parallel`) and gives the result as a hybrid record with clocks as coordinates of slope 1 | Alur and Dill 1994 (`alur1994theory`), [R-0184](../theory/R-0184.md) |
| assume-guarantee contracts on whole signals, probabilistic; contract-based controller synthesis | invariance contracts are built, in discrete time (section above) and in continuous time ({doc}`../methods/saoud2021assume`); the rest is room left | `saoud2021assume`; `saoud2021contract`; Benveniste et al. 2018 (`benveniste2018contracts`) |
| search for contracts that fit together | built for linear networks in discrete time, outside the core, in {mod}`ddma.methods.contract_search` (zonotopes; the core records of this page take boxes) | Ghasemi, Sadraddini and Belta 2020 (`ghasemi2020compositional`), [R-0167](../theory/R-0167.md) |
| controllers that see only noisy outputs (requirement 1) | a coupling that adds an external disturbance to an output (the couplings read $y$ and $w_e$), or a static measurement component; the serial composition $Q \circ S$ of a quantiser or measurement map with a system | `reissig2017feedback`, Def. III.2 and the measurement map after it |
| coordinate frames per component (cones study) | each component keeps its own frame in its builder's `Scope`; the product of frames is the frame of the network | ddma-private R-0050 (new, reviewed) |
| families of abstractions, symmetries (requirements 9, 11) | unaffected: a family is a tuple of records, a symmetry is a change of coordinates of one component | |
| one abstraction for a network, from small ones that model overlapping sets of states | built for safety outside the core, in {mod}`ddma.methods.overlapping` | Meyer, Girard and Witrant 2018 (`meyer2018compositional`), [R-0158](../theory/R-0158.md) |
| relations between products (product of feedback refinement relations, product precision under a chosen product metric) | a combination rule per relation kind, with source or proof | to be found; the product metric is part of the space (requirement 13) |
| mixed time domains in one network | refused today; needs the sampling link (core change "data and sampling") | |

## Pitfalls

- A `Network.system` holds a local dynamics function and does not pickle (as other records
  with local dynamics); store the network's parts, not its system, with comparison runs.
- A `ProductSet` with a non-Euclidean factor has no `dim`; point systems need Euclidean
  state sets, so modes go into inputs, disturbances, or a hybrid record, not into the state
  of a `DiscreteTimeSystem`.
