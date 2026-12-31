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
| one system taken apart | {func}`~ddma.core.split_system`, {func}`~ddma.core.finest_parts` | elementary: the equations are only sorted | the same `Network` record, made from one large system; `Network.system` is that system itself |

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
inputs. The output is $y_i = H_i(x_i)$, or $y_i = h_i(x_i, u_i)$ for a controller that reacts at once
(next section). A `SwitchedSystem`, whose input is a pair, is refused. Two static couplings give the inputs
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

When every output is $H_i(x_i)$ (the component is Moore), no wiring has a delay-free loop: Reissig et al. 2017,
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

### Finished controllers in a network

**A controller that reacts at once.** A tank holds $x$ too much water, and a pump changes it: $\dot x = u$. A PI controller looks at the tank once per second and adds up what it saw:

$$
u = -(0.5\, x + 0.1\, I), \qquad I^+ = I + x.
$$

The command $u$ contains the reading $x$ of the same instant, so it is no function of the controller's memory $I$ alone. ddma writes such an output as $y = h(x, u)$: a `LinearSystem` with $D \neq 0$, or any system with a {class}`~ddma.core.DirectOutput`.

**A controller that acts at fixed times.** The tank moves all the time, the controller acts once per second and its command is held in between. From $x = 1$, $I = 0$: the first command is $-0.5$, so after one second $x = 0.5$ and $I = 1$. The next command is $-(0.25 + 0.1) = -0.35$, so then $x = 0.15$ and $I = 1.5$.

```python
import numpy as np
from ddma.core import Box, ContinuousTime, LinearCoupling, LinearSystem, interconnect
from ddma.methods.given_controller import FinishedController

line, nothing = Box([-np.inf], [np.inf]), Box([], [])
tank = LinearSystem([[0.0]], [[1.0]], line, line, time=ContinuousTime())
pi = FinishedController(D=[[-0.5]], A=[[1.0]], B=[[1.0]], C=[[-0.1]])
net = interconnect(
    [tank, pi.as_system(period=1.0)],
    names=["tank", "PI"],
    input_coupling=LinearCoupling(F_y=[[0, 1], [1, 0]]),  # each reads the other
    input_space=nothing,
)
net.system.step([1.0, 0.0], None)  # (0.5, 1)
net.system.step([0.5, 1.0], None)  # (0.15, 1.5)
net.linear_system().A  # [[0.5, -0.1], [1, 1]]
```

{meth}`FinishedController.as_system <ddma.methods.given_controller.FinishedController.as_system>` makes a part out of a PID or a state-space controller, with its limits.

What the network says ([R-0376](../theory/R-0376.md)):

- **It speaks at the instants of the controllers** $t = k\tau$, not between them. Between two instants the continuous-time parts keep acting on each other. The external input and the disturbance are held over a period, as in every sampled system of ddma ({doc}`time`).
- **The step is exact** (a matrix exponential) when the continuous-time parts and the couplings are linear. Otherwise Runge-Kutta steps approximate it, without a bound on the error, and guarantees say so.
- All controllers next to continuous-time parts need the same period.
- {meth}`Network.linear_system <ddma.core.Network.linear_system>` gives a network of linear parts as one `LinearSystem`, which more methods can read. A controller with limits is not linear.

**Loops at the same instant are refused.** Suppose the pump also shook the sensor, so that the tank shows $x + 0.3\, u$. Then the reading needs the command, and the command needs the reading, both now. ddma names the parts of such a loop and stops. Three ways out: put a delay of one step into the loop, if the real parts have one; write the two parts as one system; or, if a link that ddma assumes does not exist, say so. ddma knows the links of linear parts and linear couplings. For your own functions it assumes that everything depends on everything; `depends` of `DirectOutput` and `reads` of {class}`~ddma.core.Coupling` say what is missing. When such a claim gives outputs that do not fit the inputs, the step stops with an error.

Two parts may read each other at the same instant through different channels, as long as no output needs itself.

**Methods that look at one part at a time**, such as contracts, refuse a network in which a part reacts at once. In discrete time, join each controller with what it controls first, and show only the output that the others read: `interconnect([room, pi], outputs=["room"], ...).linear_system()` is one part. Do not do this with parts that act on each other in continuous time: a joined pair counts as sampled, and its output would be held between the instants for the neighbour, which the real one does not do. Wire all of them in one network. `interconnect` refuses a sampled system next to a continuous-time part. Two sampled systems that read each other are accepted, but the network is then marked as an approximation: nothing is claimed about continuous time.

### One system taken apart

Many networks arrive as one large system. {func}`~ddma.core.split_system` sorts its equations into parts. Example with three states:

$$
x_1^+ = 0.5\, x_1 + 0.1\, x_3 + u_1, \qquad x_2^+ = 0.4\, x_2 + 0.2\, x_1 + u_2, \qquad x_3^+ = 0.9\, x_3 + x_1.
$$

States 1 and 3 as part $a$ and state 2 as part $b$: part $a$ has the state $(x_1, x_3)$ and the input $u_1$ and receives nothing. Part $b$ has the state $x_2$ and the input $u_2$ and receives $w_b = x_1$.

```python
import numpy as np
from ddma.core import Box, LinearSystem, split_system

A = np.array([[0.5, 0.0, 0.1], [0.2, 0.4, 0.0], [1.0, 0.0, 0.9]])
B = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
system = LinearSystem(A, B, state_space=Box([-1] * 3, [1] * 3), input_space=Box([-1] * 2, [1] * 2))
net = split_system(system, [(0, 2), (1,)], [(0,), (1,)], names="ab")
net.neighbours  # ((), (0,)): part b reads part a
net.split([0.1, 0.2, 0.3])  # the states of a, (0.1, 0.3), and of b, (0.2,)
net.component_inputs([0.1, 0.2, 0.3], [0.0, 0.0])[1]  # b gets u = 0 and w = 0.1
```

Without lists, `split_system` takes the smallest parts that share no input ({func}`~ddma.core.finest_parts`). For a system that is not linear, say with `depends` which state and input each next state depends on (for example from bounds of the derivatives);
otherwise everything is taken to depend on everything. A part receives the states it reads, then the whole disturbance of the system, so a disturbance that reaches two parts is not lost. The state set must be a box. Systems with random noise are not split: wire them with `interconnect`.

`Network.state_index` and `Network.input_index` say where a part's states, and the inputs it decides, stand in the whole state and input. After `interconnect` the parts stand one after the other.
With an input coupling of your own, ddma cannot know who decides which external input: say it with `input_index`.

**Methods for networks read this record**, whichever way it was made:
{func}`~ddma.methods.small_gain.network_safety`, {func}`~ddma.methods.approximate_composition.from_bounds`,
{func}`~ddma.methods.contract_search.find_contracts` and {func}`~ddma.methods.sampled_network.build_network_model`.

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
{doc}`../methods/saoud2021assume`). The synthesis method of
`saoud2021contract` is built in discrete time, see below.

## Contracts with a time limit

"I always stay between 15 and 25 degrees" is often not enough. A room that starts cold can promise "between 19 and 21
**within 10 minutes**", and its neighbour would like to use that. Every box in a contract can therefore also be a
{class}`~ddma.core.Promise` about the whole signal:

| promise | in words | in ddma |
|---|---|---|
| timetable | at most 5 degrees off now, at most 4.6 after one step, ... | `Promise.timetable([Box([-5], [5]), Box([-4.6], [4.6]), ...])` |
| deadline | in the target at some moment in the first 10 steps; the clock starts once | `Promise.deadline(target, 10, before=..., then=target)` |
| back within | whenever outside the target, back in it within 10 steps; the clock starts each time | `Promise.back_within(target, 10, limits=...)` |
| at most once | the door opens at most once in any 30 steps | `Promise.at_most_once(shut, open, 30)` |

`both` joins two promises about one signal, `Promise.stack` puts promises about several signals side by side, and
{func}`~ddma.core.steps_within` turns minutes into steps. `Promise.from_automaton` takes any deterministic automaton of the kind "once
broken, always broken".

**Why it works.** Room 1 needs what room 2 promises, and room 2 needs what room 1 promises. This is no vicious circle, because each room's
promise for the *next* step uses only what the other one has kept *up to now*. Take $x_1^+ = 0.8\, x_1 + 0.1\, x_2 + d$, $|d| \le 0.1$, and the same for room 2. Both start
at most 5 off, so after one step both are at most $0.8 \cdot 5 + 0.1 \cdot 5 + 0.1 = 4.6$ off, after two steps at most $4.24$, after ten at most $2.4$. (Published for
promises of this kind: `abadi1995conjoining`, Thm. 3; see [R-0239](../theory/R-0239.md).)

**Why "some day" is refused.** Two rooms copy each other's last temperature. Each can truthfully say "if you are warm some day, so am I".
Both start cold, and both stay cold for ever. With time limits the trick is found out: "warm by step 5 if you are warm by step 4" is true for each
room, but then someone has to be warm first, and the check says so. A promise without a limit raises an error.

```python
from ddma.core import Box, Contract, LinearCoupling, LinearSystem, Promise, interconnect

sizes = [5.0]
for _ in range(10):  # what both rooms can promise
    sizes.append(0.9 * sizes[-1] + 0.1)
table = Promise.timetable([Box([-s], [s]) for s in sizes])
weather = Box([-0.1], [0.1])
contract = Contract(table, disturbances=Promise.stack([table, weather]))
room = LinearSystem(
    [[0.8]],
    E=[[0.1, 1.0]],
    state_space=Box([-30], [30]),
    input_space=Box([], []),
    disturbance=Box([-30, -0.1], [30, 0.1]),
    initial=Box([-5], [5]),
)
net = interconnect(
    [room, room],
    reads="state",
    disturbance_coupling=LinearCoupling(
        F_y=[[0, 1], [0, 0], [1, 0], [0, 0]], F_v=[[0, 0], [1, 0], [0, 0], [0, 1]]
    ),
    disturbance=Box([-0.1, -0.1], [0.1, 0.1]),
    contracts=[contract, contract],
)
net.check_contracts().proven  # True: both rooms are at most 2.4 off after 10 steps
```

**What is checked.** Compatibility: the promises are run side by side, step by step, through all combinations that can occur. A part: boxes of
states for each stage of its promise. Both give a proof, a counterexample, or "not decided" with the reason. `falsify_contracts` also reads promises.

**Who builds the controller?** {func}`ddma.methods.promise_control.control_part` searches a controller for one part that keeps its promise as long as the others keep
theirs. With `knows="time"` it uses only its own state and the clock, with `knows="received"` also what arrived in earlier steps; a door that opens now and then needs the second.
{func}`ddma.methods.attractivity_contracts.attractivity_contracts` finds timetables and controllers for all parts together ({doc}`../methods/apazaperez2021compositional`). Give the promises a little
slack (some percent): cells on the edge of a tight promise are lost.

**Limits.** Once what a part receives has broken its assumption, for example because a neighbour broke a promise, the part owes nothing any more. All parts must share one step length. A promise without a limit and continuous time are not covered.

## Contracts with a probability

A room with random disturbances (people open windows) cannot promise anything for sure. It can promise: "if my neighbours stay comfortable, I stay comfortable for the
whole day **with probability 0.99**". In ddma the contract then has two more numbers, `probability` and the last step `horizon`, and the part is a
{class}`~ddma.core.StochasticSystem`. The probability is for the whole run, not for one step.

**How the numbers combine.** Ten rooms that promise 0.99 each:

| the bad luck of the rooms | all ten together, at least | in ddma |
|---|---|---|
| independent: every room has its own | $0.99^{10} = 0.904$ | the default |
| may be shared: the same weather for all | $1 - 10 \cdot 0.01 = 0.90$ | `interconnect(..., noise=joint law)` |

The product is wrong for shared bad luck. Two rooms with 0.99 each, one hit by storms from the north, the other by storms from the south, never on the same day: together 0.98, less than
$0.99 \cdot 0.99 = 0.9801$. ddma sorts the parts into groups that share noise, adds the failures inside a group and multiplies between groups. For Gaussian noise it reads the groups from the covariance; for
other joint laws all parts are one group, unless you say otherwise with `noise_groups`.

The other way round, {func}`~ddma.core.share_probability` splits a goal for the network into equal shares: all ten rooms together 0.9 needs 0.98952 from each with independent noise, and 0.99 with shared noise.

```python
from ddma.core import Box, Contract, GaussianNoise, LinearCoupling, LinearSystem
from ddma.core import StochasticSystem, check_contracts, interconnect
from ddma.methods.random_promise_control import control_random_part

comfort = Box([-1], [1])
quiet = LinearSystem(  # x+ = 0.8 x + 0.1 (other room) + u + noise
    [[0.8]],
    [[1.0]],
    E=[[0.1]],
    state_space=comfort,
    input_space=Box([-1], [1]),
    disturbance=comfort,
    initial=Box([0], [0]),
)
room = StochasticSystem.from_nominal(quiet, GaussianNoise(std=[0.35]))
contract = Contract(comfort, disturbances=comfort, horizon=5)
c = control_random_part(room, contract, [-0.5, -0.25, 0.0, 0.25, 0.5], cells=60)
loop = c.closed_loop()  # the room with its controller; loop.contract has the proven number
net = interconnect(
    [loop, loop],
    disturbance_coupling=LinearCoupling([[0, 1], [1, 0]]),
    contracts=[loop.contract, loop.contract],
)
report = check_contracts(net)
report.probability  # both rooms comfortable for 5 steps, at least: the square of one room's number
```

{func}`~ddma.methods.random_promise_control.control_random_part` looks at one room only, so 100 equal rooms cost no more than one (`examples/rooms_with_promises.py`). The joint model of
{class}`~ddma.core.FactoredTransitions` ([Random systems](stochastic.md)) gives better numbers on the same grid, but ends at about five rooms. {func}`~ddma.core.estimate_contracts` simulates the network
and counts how often all promises are kept: a test, no proof.

**Why a part must be proven against neighbours that react.** Room 1 tosses a coin, shows it, and is unhappy if the same side comes back a step later. Against every recorded signal it is happy at least half of the
time. But if its neighbour just passes on what it sees, the coin always comes back, and room 1 is never happy. So ddma does not accept numbers that were measured with recorded signals. A random part needs a
proof against everything that it could receive, also in answer to what it did before; otherwise the answer is "not decided".

The rules are published for independent noise (`lavaei2023compositional`, Thm. 3.3; `kazemi2024assume`, Thm. 10) and, on whole traces, for shared noise (`vin2025scenicprover`, Thm. 4); see [R-0241](../theory/R-0241.md) for the
common proof. Method page: {doc}`../methods/lavaei2023compositional`.

**Limits.** The noise of one step must be independent of the past. Noise laws that are known only from samples are refused. Controllers need a last step. When one part breaks its promise, nothing is claimed about the others from then on.

## Promises found by the computer

You do not have to write the promises yourself. Give a goal for each part, and {func}`ddma.methods.promise_search.find_promises` returns promises that fit
together, a controller for each part, and the proof for the whole network.

A promise is a trade: when part 1 promises to stay in a small box, part 2 has less to fear, but part 1 has more work. Take two parts with
$x_i^+ = 1.2\, x_i + 0.3\, x_j + u_i$, $|u_i| \le 0.4$ and the goal $|x_i| \le 1$. If both promise only their goal, a part at 1 can be pushed to $1.2 + 0.3 - 0.4 = 1.1$, which is outside. If both
promise 0.8, a part at 0.8 comes to at most $0.96 + 0.24 - 0.4 = 0.8$: both promises hold for ever. The pair $(1, 0.5)$ works too, so there
is no single best answer. ddma gives every part the same share of its goal, as large as possible, and you can set weights. See
{doc}`../methods/eqtami2019quantitative` and [R-0240](../theory/R-0240.md).

A controller that sees a neighbour can promise more. `sees={"room 1": ["room 2"]}` says who reads whom.

## Where the rest goes (room left, not built)

| need | where it goes | source to start from |
|---|---|---|
| one system taken apart into pieces (sums, nonlinear functions) that are abstracted one by one and connected | built: {mod}`ddma.methods.modular_abstraction` ([method page](../methods/kim2018abstractions.md)); its modules are maps between numbers, not `ddma.core` systems with outputs, so a `Network` is not read directly | `kim2018abstractions`, Defs. 1 to 7 |
| hybrid automata: mode in the state, guards, resets, invariants | **built** (24 Dec 2026): {class}`~ddma.core.HybridSystem`, see [Hybrid systems](hybrid.md); its state set is {class}`~ddma.core.ModeRegions`, pairs of a mode and a point, so that modes may have different numbers of coordinates | `tabuada2009verification`, Def. 7.3; Henzinger 1996 (`henzinger1996theory`) |
| discrete-time step semantics of a hybrid automaton (jump then flow, or flow then jump) | **built**: {class}`~ddma.core.StepRule`, both orders, jump then flow by default (Anas, 24 Dec 2026) | new (R-0181) |
| dwell-time switching (mode and time since the last switch in the state) | the hybrid record above with a counter; today inside `ddma.methods.switched_symbolic` | `girard2010approximately`, Thm. 4.2 |
| timed automata | built outside the core: {mod}`ddma.methods.timed_automata` puts timed automata side by side with common events ({func}`~ddma.methods.timed_automata.parallel`) and gives the result as a hybrid record with clocks as coordinates of slope 1 | Alur and Dill 1994 (`alur1994theory`), [R-0184](../theory/R-0184.md) |
| assume-guarantee contracts on whole signals in continuous time; promises that hold again after a neighbour's fault; promises written in temporal logic | built: boxes, in discrete time (section above) and in continuous time ({doc}`../methods/saoud2021assume`), and promises with a time limit in discrete time, with controllers for single parts, for sure or with a probability (sections above); the rest is room left | `saoud2021contract`; Benveniste et al. 2018 (`benveniste2018contracts`) |
| search for contracts that fit together | built for boxes and timetables on grids, any parts with `successor_box`: {mod}`ddma.methods.promise_search` (section above); and for linear networks in discrete time in {mod}`ddma.methods.contract_search`, which reads a `Network` (its promises are zonotopes; the contracts of this page take boxes) | Ghasemi, Sadraddini and Belta 2020 (`ghasemi2020compositional`), [R-0167](../theory/R-0167.md); `eqtami2019quantitative`, [R-0240](../theory/R-0240.md) |
| controllers that see only noisy outputs (requirement 1) | a coupling that adds an external disturbance to an output (the couplings read $y$ and $w_e$), or a static measurement component; the serial composition $Q \circ S$ of a quantiser or measurement map with a system | `reissig2017feedback`, Def. III.2 and the measurement map after it |
| coordinate frames per component (cones study) | each component keeps its own frame in its builder's `Scope`; the product of frames is the frame of the network | ddma-private R-0050 (new, reviewed) |
| families of abstractions, symmetries (requirements 9, 11) | unaffected: a family is a tuple of records, a symmetry is a change of coordinates of one component | |
| one abstraction for a network, from small ones that model overlapping sets of states | built for safety outside the core, in {mod}`ddma.methods.overlapping` | Meyer, Girard and Witrant 2018 (`meyer2018compositional`), [R-0158](../theory/R-0158.md) |
| relations between products (product of feedback refinement relations, product precision under a chosen product metric) | a combination rule per relation kind, with source or proof | to be found; the product metric is part of the space (requirement 13) |
| mixed time domains in one network | built for one common period (section on finished controllers); controllers with different periods are refused | [R-0376](../theory/R-0376.md) |
| loops at the same instant that have exactly one solution | refused; a proof of the one solution (for linear parts an invertible matrix) would have to come first | |

## Pitfalls

- A `Network.system` holds a local dynamics function and does not pickle (as other records
  with local dynamics); store the network's parts, not its system, with comparison runs.
- A `ProductSet` with a non-Euclidean factor has no `dim`; point systems need Euclidean
  state sets, so modes go into inputs, disturbances, or a hybrid record, not into the state
  of a `DiscreteTimeSystem`.
