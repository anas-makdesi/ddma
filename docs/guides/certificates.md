# Certificate functions

A grid proves something about a system by looking at every cell. A *certificate function* $V$ does it with one inequality: it says how $V$ can change in one step, and everything about long runs follows. This page shows the common base in ddma. The mathematics is [R-0295](../theory/R-0295.md), the symbols are on the [Concepts](../getting-started/concepts.md) page.

You give a function, and ddma proves the inequality or says why not. For linear systems it can also look for a quadratic function (section "Many states"); other methods that search for $V$ can use the check as their last, independent step.

## One system

$x^+ = 0.5\,x + w$ with $|w| \le 1$, on $[-10, 10]$. Take $V(x) = |x|$, so $V^+ \le 0.5\,V + 1$.

```python
import numpy as np
from ddma.core import Box, Decrease, LinearSystem, MaxAffine, check_certificate

none = Box(np.zeros(0), np.zeros(0))  # no input
system = LinearSystem([[0.5]], None, Box([-10], [10]), none, E=[[1.0]], disturbance=Box([-1], [1]))
V = MaxAffine.distance([0.0])  # |x|
certificate = check_certificate(system, V, Decrease(kappa=0.5, c=1.0))
certificate.slacks  # decrease 0 (tight at every state), stays 4 (from 10 to at most 6)

certificate.settles(Box([-2.5], [2.5])).claim.steps  # 4: 10, 6, 4, 3, 2.5
certificate.safety(Box([-5], [5]), level=4.0)  # [-4, 4] is never left
```

`settles` is the claim "from some step on, for ever". `safety` only needs that one level is never crossed; $V$ may grow below it. If that is all you want, ask for less with `barrier_decrease(level)`.

`certificate.as_abstraction(4.0)` gives the same fact as a finite model with two cells, inside and outside, so chains of abstractions and refinement apply to it.

If the system has an input, a certificate can also guard it. For $x^+ = 0.5\,x + u + w$ and the level 4, the inputs at $x = 4$ must satisfy $2 + u + 1 \le 4$. `safe_inputs(x)` is the set of these inputs, here $[-5, 1]$, and `correct(x, u)` changes a request $u = 3$ into the nearest safe one, 1, and leaves a safe request as it is. (Linear systems with a `MaxAffine` function.)

```python
from ddma.core import AffineFeedback, barrier_decrease

driven = LinearSystem(
    [[0.5]], [[1.0]], Box([-10], [10]), Box([-9], [9]), E=[[1.0]], disturbance=Box([-1], [1])
)
guard = check_certificate(driven, V, barrier_decrease(4.0), AffineFeedback([[0.0]]))
guard.correct([4.0], [3.0])  # 1.0
```

## Is there an input at all?

Take $x^+ = 2x + u + w$ with $|u| \le 5$ and $|w| \le 1$. Can a controller keep $|x| \le 4$? At $x = 4$ the best input is $-5$, and $8 - 5 + 1 = 4$: yes, just. Can it keep $|x| \le 5$? $10 - 5 + 1 = 6$: no controller can. `SomeInput()` in place of a controller asks this question:

```python
from ddma.core import CertificateNotProven, SomeInput

pushed = LinearSystem(
    [[2.0]], [[1.0]], Box([-10], [10]), Box([-5], [5]), E=[[1.0]], disturbance=Box([-1], [1])
)
kept = check_certificate(pushed, V, barrier_decrease(4.0), SomeInput())
kept.correct([4.0], [0.0])  # -5.0
kept.correct([1.0], [0.0])  # 0.0, nothing to correct
try:
    check_certificate(pushed, V, barrier_decrease(5.0), SomeInput())
except CertificateNotProven as e:
    print(e)  # at the state [-5.] (or [5.]) no input keeps the level 5 for every disturbance
```

$V$ is asked nothing outside the set, and inside it may grow: from $x = 1$ the run may go to 3.

## Sets made of boxes, and monotone systems

The set may also be a union of boxes. {class}`~ddma.core.BoxUnion` is the function $V$ that is at most 0 exactly there. The check takes one box after the other: some input must take the whole box into *one* box of the set. Boxes are not cut, so many states are no problem by themselves; many boxes are.

For a *monotone* system (more now means more later, such as speed or temperature) and a set "everything below one of these corners", the worst state of each part is its corner. One step from each corner decides. The system $x^+ = 0.5\,x + 1$ from the corner 4 goes to $3 \le 4$: all $x \le 4$ can be kept.

```python
from ddma.methods.monotone_invariants import MonotoneStep, check_lower_set

half = MonotoneStep(lambda x, u, d: 0.5 * x + 1, n=1, m=0)
below = half.system(Box([-np.inf], [5]))
check_lower_set(below, [[4.0]]).slacks  # decrease 1 (from 4 to 3), stays 2 (3 is below 5)
```

The page {doc}`../methods/saoud2023characterization` shows an example with two inputs, and `largest_invariant`, which finds the largest such set. Data-driven sets of this kind can be checked the same way: {func}`~ddma.methods.monotone_invariants.envelope_certificate` proves the result of {func}`ddma.monotone_envelope` a second time, on a way that does not use how it was found.

A set for a system with 1,000 states can be proven this way in 1,000 dimensions with one step, if one corner is enough. This shows that the check is cheap. It does not show that problems with many states are easy: a set with a curved boundary needs many corners, and their number grows quickly with the number of states.

## Two systems

Now the system has an input, and a model without disturbance is used to plan. $V(x, \hat x) = |x - \hat x|$ is the gap.

```python
from ddma.core import SystemPair

plant = LinearSystem(
    [[0.5]], [[1.0]], Box([-100], [100]), Box([-9], [9]), E=[[1.0]], disturbance=Box([-1], [1])
)
model = LinearSystem([[0.5]], [[1.0]], Box([-90], [90]), Box([-5], [5]))
gap = MaxAffine.gap([[1.0]], [[1.0]])
pair = check_certificate(SystemPair(plant, model), gap, Decrease(0.5, 1.0, level=2.0))
pair.precision()  # 2.0
pair.as_abstraction().relation.kind  # 'alternating_simulation'
```

Without a controller both systems take the same input. `AffineFeedback(K, k0, L)` gives another answer $u = K z + L \hat u + k_0$ with $z = (x, \hat x)$. With `answers="abstract"` the roles change: every input of the plant is answered by the model, and what holds for all runs of the model holds for the plant.

## Many states: one matrix

For a linear system and $V(x) = x^\top P x$ no state has to be looked at one by one. Take

$$x_1^+ = 0.5\, x_1 + x_2, \qquad x_2^+ = 0.5\, x_2, \qquad V(x) = x_1^2 + 4 x_2^2 .$$

Does $V$ shrink by the factor 0.75 per step? $0.75\, V(x) - V(x^+) = 0.5\, x_1^2 - x_1 x_2 + x_2^2$ belongs to the matrix with rows $(0.5, -0.5)$ and $(-0.5, 1)$. Its corner 0.5 and its determinant 0.25 are positive, so the difference is never negative, at no state of the plane.

```python
from ddma.core import Quadratic

plane = Box([-np.inf] * 2, [np.inf] * 2)
system = LinearSystem([[0.5, 1.0], [0.0, 0.5]], None, plane, none)
shrinks = check_certificate(system, Quadratic(np.diag([1.0, 4.0])), Decrease(0.75))
shrinks.rule  # 'matrix'
shrinks.settles(Box([-1, -1], [1, 1]), start=100.0).claim.steps  # 17: 100 * 0.75^17 < 1
```

With 50 states it is still one matrix. Disturbances, levels, inputs, limits and pairs of systems are allowed ([R-0307](../theory/R-0307.md)).

{mod}`ddma.methods.invariant_ellipsoids` looks for $P$ and a feedback $u = K x$, and proves what it finds with the same rule. For $x^+ = 2x + u + w$ with $|u| \le 5$ and $|w| \le 1$ it finds the interval $[-4, 4]$, the best that any controller can do:

```python
from ddma.methods.invariant_ellipsoids import largest_ellipsoid  # needs CVXPY

pushed = LinearSystem(
    [[2.0]], [[1.0]], Box([-10], [10]), Box([-5], [5]), E=[[1.0]], disturbance=Box([-1], [1])
)
found = largest_ellipsoid(pushed, design=True)
found.K, found.P[0, 0] ** -0.5  # -1.25 and 4.0
```

## Polynomials: sums of squares

If the system is a polynomial, $x^+ = 0.5\,x + 0.125\,x^3 + w$ with $|w| \le 0.25$, and $V = x^2$, then $1 - V(x^+)$ is a polynomial too. To show that it is never negative while $V \le 1$, write it as a sum of squares plus nonnegative multiples of $1 - x^2$ and $0.0625 - w^2$. A solver looks for such a form, and ddma checks it in fractions ([R-0314](../theory/R-0314.md)).

```python
from ddma.core import PolynomialFunction, PolynomialSystem, barrier_decrease

cubic = PolynomialSystem.of(  # needs CVXPY
    lambda x, u, w: [0.5 * x[0] + 0.125 * x[0] ** 3 + w[0]],
    Box([-2], [2]),
    disturbance=Box([-0.25], [0.25]),
)
kept = check_certificate(cubic, PolynomialFunction.of(lambda x: x**2, 1), barrier_decrease(1.0))
kept.slacks["decrease"]  # 0.2341, true value 0.234375 (from x = 1 to 0.875)
kept.safety(avoid=Box([1.5], [2.0]))  # never enters [1.5, 2]
```

{doc}`../methods/samari2024trajectory` looks for $V$ and for a controller, also when the system is only known from noisy measurements.

## Settling at a point

$x^+ = 0.5\,x + 0.125\,x^3$ on $[-1, 1]$: a run from 1 goes to 0.625, 0.343, 0.177, … Do all runs settle at 0 itself, not only near it? The slope of the map is between 0.5 and 0.875, and 0 goes to 0, so $(x^+)^2 \le 0.875^2\,x^2 = 0.765625\,x^2$. That is $V^+ \le \kappa V$ for $V = x^2$ with nothing added, also for the smallest $x$ ([R-0328](../theory/R-0328.md)).

```python
from ddma.core import Box, Decrease, PolynomialSystem, Quadratic, check_certificate

cubic = PolynomialSystem.of(lambda x, u, w: [x[0] / 2 + x[0] ** 3 / 8], Box([-1], [1]))
falls = check_certificate(cubic, Quadratic([[1.0]]), Decrease(0.8), rule="slopes")
falls.settles_at().claim  # SettlesAt: V(x_k) <= 0.8^k
```

`settles_at` is the claim "closer and closer to 0"; `settles` (above) is "in this set from some step on" and also works with a disturbance. {doc}`../methods/giesl2014computation` looks for $V$, for a feedback, and for a large region from which runs settle.

## An unknown system: single steps and slope limits

Nobody gives you the equation of the price $x$ of some product. But you may know that its slope is between 0.7 and 0.9 (a price that is 1 higher now is 0.7 to 0.9 higher next month), and you can look at single months: from 1.6 it goes to 1.78. Near 1.6 the next price can't be far from 1.78, so one step says something about a whole interval of prices. ddma cuts the state set into intervals (boxes, for more states) until a step proves each one: large ones where the margin is large, small ones where it is small ([R-0319](../theory/R-0319.md)).

```python
from ddma.core import SystemFromSamples
from ddma.methods.sampled_certificates import find_barrier

price = SystemFromSamples(
    Box([0.5], [2.7]),
    slope_lo=[[0.7]],
    slope_hi=[[0.9]],
    ask=lambda x, u: 0.8 * x + 0.5,  # an experiment or a simulator; it may also be data=...
)
first, avoid = Box([0.5], [0.6]), Box([2.6], [2.7])
found = find_barrier(price, first, avoid)
found.note  # about ten steps were asked for
found.safety(start=first, avoid=avoid)  # for ever, for every system with these slopes and steps
```

The result holds for every state, not for most. It rests on the slope limits, and the guarantee names them. {doc}`../methods/bobiti2016sampling` has more, also the search for a controller from recorded data.

## Only recorded runs: one new run, with a probability

Now you know neither equations nor slope limits. You have recordings: 1000 times a robot started somewhere in the start area, at random, and moved for 100 steps. None hit the wall. Then a new run hits it with probability at most $1.15\,\%$, with confidence $99.999\,\%$. That is {func}`~ddma.core.count_runs`, and no function is needed for it.

A function $V$ can say *why*: it is low on the start area, high at the wall, and along the runs it climbs too slowly to get there. It costs something, since it was chosen from the same runs, so its number is a little larger than the one of the count ([R-0322](../theory/R-0322.md)). Both speak about one new run from the same start area, drawn in the same way, for 100 steps. This is much less than the certificates above say: they hold for every state and for ever. {doc}`../methods/rickard2026datadriven` has the code.

## Noise that is only known from samples

The price follows $x^+ = 0.5\,x + w$. Nobody gives you a bound for the noise $w$, only values that were measured. A certificate for every noise value is then not possible. But you can ask how seldom the noise leads out of $S = [-1, 1]$: a value with $|w| \le 0.5$ keeps every state of $S$ inside, a larger one does not. If all of 688 independent samples keep $S$, then with confidence 0.999 a new value fails with probability at most 0.01, and ten steps are safe with probability at least $0.99^{10} = 0.904$, from every state of $S$ ([R-0325](../theory/R-0325.md)).

```python
import numpy as np
from ddma.core import PolynomialFunction, PolynomialSystem, check_with_noise_samples

price = PolynomialSystem.of(lambda x, u, w: [0.5 * x[0] + w[0]], Box([-3], [3]), n_w=1)
measured = np.random.default_rng(0).uniform(-0.45, 0.45, (688, 1))
V = PolynomialFunction.of(lambda x: x**2, 1)
seldom = check_with_noise_samples(price, V, 1.0, measured)
seldom.zeta  # at most 0.01 per step
seldom.safety(10)  # ten steps, with probability at least 0.904
```

$V$ and the level must be chosen without these samples. {doc}`../methods/wu2026pac` splits the samples and looks for $V$. The result is not a `Certificate`, because it speaks about a number of steps and a probability.

## A neural network as function

$V$ may be any formula. Take $x^+ = 0.5\,x + 0.4 \sin x$ on $[-3, 3]$ and a network with two neurons, $V(x) = 2 + \tanh(x - 1) - \tanh(x + 1)$. It grows with $|x|$: $V(0) = 0.48$, $V(1) = 1.04$, $V(3) = 1.96$. Since $|x^+| \le 0.9\,|x|$, no set $V \le \ell$ is ever left. ddma does not see this argument. It cuts $[-3, 3]$ into intervals, follows an affine function of $x$ through the step and the network, and proves each piece ([R-0337](../theory/R-0337.md)).

```python
from ddma.core import DiscreteTimeSystem
from ddma.methods.neural_certificates import CertificateNetwork

bent = DiscreteTimeSystem(lambda x, u, w: 0.5 * x + 0.4 * np.sin(x), Box([-3], [3]), none)
net = CertificateNetwork([[[1], [1]], [[1, -1]]], [[-1, 1], [2]], ["tanh"])
small = check_certificate(bent, net, barrier_decrease(1.0))
small.rule  # 'expressions'
```

{doc}`../methods/wooding2026kinductive` trains such a network, with the failing states of one proof as new samples for the next training, and lets $V$ grow for some steps if it comes back.

## A network: one function per part

Two rooms warm each other: $x_1^+ = 0.5\,x_1 + 0.25\,x_2 + d_1$ with $|d_1| \le 1$, and the same for $x_2$. Each promises $|x_i| \le 4$. Room 1 then reaches at most $2 + 1 + 1 = 4$, so it keeps its promise, and so does room 2. Neither can be the first to break it, so nobody ever does. {func}`~ddma.methods.network_certificates.certify_network` checks one part at a time, so the work grows with the number of different parts and not with the size of all of them together; {func}`~ddma.methods.network_certificates.find_certificates` looks for ellipsoids and feedbacks. See {doc}`../methods/jagtap2020compositional` and [R-0331](../theory/R-0331.md).

## Random noise: a function that bounds a chance

If noise that is added to the state can be arbitrarily large, every bounded set is left at some time. Then $V$ bounds a chance. Give two safe cells the values 0 (middle) and 0.25 (edge) and every unsafe state the value 1. If the mean of $V$ grows by at most 0.025 per step, then from the middle at most $10 \cdot 0.025 = 25\,\%$ of the runs become unsafe in ten steps ([R-0334](../theory/R-0334.md)). {func}`~ddma.methods.piecewise_barriers.find_barrier` finds the best values for the cells of a grid, {func}`~ddma.methods.piecewise_barriers.check_barrier` proves any values. On the same cells the grid method {func}`~ddma.core.probability_bounds` is never worse and often much better, see {doc}`../methods/mazouz2026piecewise`.

## Relations and safe cells are certificates too

A certificate is first a *set that is never left*. $\{V \le \ell\}$ is one way to write such a set. The pairs of a simulation relation are another, and so are the safe cells of a grid. {func}`~ddma.core.invariant_set` reads all of them in the same way: who is in, what is proven, and who chooses when.

```python
from ddma.core import invariant_set

pairs = invariant_set(pair.as_abstraction())
pairs.contains([3.0], [1.0])  # True: the gap is 2
pairs.in_words()
# for every abstract input, some concrete input, every concrete successor,
# some abstract successor: in the set again
```

The order matters. "Some concrete input" may depend on the abstract input before it, but not on the disturbance after it. For a grid, `invariant_set(abstraction, cells=mask)` checks that the marked cells can be kept and gives the set of states behind them. A relation asks one thing more than a set: the outputs of its pairs must match. That plays the part of the safe set.

## How the inequality is proven

| rule | function | system | result |
|---|---|---|---|
| `"linear"` | `MaxAffine` | linear, affine controller | exact smallest slack |
| `"vertices"` | `MaxAffine`, only one level kept ($\kappa = 0$) | one linear system, `SomeInput()` | whether some input works at every corner of the set, which is enough for the whole set |
| `"matrix"` | `Quadratic` | linear, affine controller, any number of states | a proven slack, exact for the multipliers found |
| `"sos"` | `PolynomialFunction`, `Quadratic` | polynomial or linear, with an affine or polynomial controller; also learned from data | a proven slack; needs CVXPY; few states, or low degrees |
| `"pieces"` | `BoxUnion`, a set made of boxes ($\kappa = 0$) | one system with `successor_box`; no controller, `SomeInput()` or `PieceInputs` | one step per box; for a monotone system one step per corner, and then exact |
| `"samples"` | polynomial, `Quadratic`, `MaxAffine` | known only from single steps and slope limits (`SystemFromSamples`), with an affine or polynomial controller or free inputs | a lower bound of the slack; no equality; few dimensions |
| `"slopes"` | `Quadratic`, $V^+ \le \kappa V$ with nothing added | one nonlinear system that rests at 0 and has slope limits (`PolynomialSystem`, `SystemWithSlopes`), with $u = K x$ | proven also at 0 itself; few dimensions, no disturbance |
| `"expressions"` | `ExpressionFunction`: a formula in NumPy, for example a neural network | linear, or `dynamics` written in NumPy, with a controller of the same kind or free inputs; also pairs | a lower bound of the slack; no equality; few dimensions |
| `"boxes"` | anything with `V(z)` and `bounds(lo, hi)`, for example `Quadratic` | anything with `successor_box`, also models learned from data | a lower bound of the slack; needs a bounded state set and few dimensions |

The rule is chosen automatically (in at most 6 dimensions the slopes and the boxes are also tried when the matrix, the sums of squares or the slopes do not succeed), and {func}`~ddma.core.register_certificate_rule` adds one. If a condition is not proven, {class}`~ddma.core.CertificateNotProven` holds the slacks and, when one was found, a state where it fails. Without such a state nothing is refuted. The boxes cannot prove an inequality that is tight on a whole region; give it a little room (a larger $c$).

An inequality that is tight may miss by the last digit of a computer number. Then the guarantee says so, as an assumption called "rounding". A little more room, or `tol=0`, avoids it.

Three conditions are checked: the inequality, that the next state stays in the state set (outside it the model says nothing), and that the controller gives inputs the system has.

## What a check covers

{class}`~ddma.core.Evidence` keeps five things apart: the states covered (every state; all but a share; one new run), the confidence that drawn data did not mislead, the time covered, the assumptions, and whether $V$ was fixed before the data that check it. If the inequality may fail on a small share of the states, `safety`, `settles` and `as_abstraction` refuse: a run can step into that share (the example is in the notes of [R-0295](../theory/R-0295.md)).

## Functions ddma already had

`DriftCondition`, the simulation functions of hierarchical and compositional control, incremental Lyapunov functions and bisimulation functions have a method `decrease()` that gives their numbers as a {class}`~ddma.core.Decrease`. Their results are unchanged.

## Not yet

Continuous time in the shared check (`Decrease` itself has it), inequalities about a mean in the shared check, quadratic functions with `SomeInput()`, and settling at a point slower than every rate $\kappa^k$ (as for $x^+ = x - x^3$).
