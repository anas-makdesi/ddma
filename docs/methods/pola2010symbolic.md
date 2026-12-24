# Symbolic models of time-delay systems (Pola, Pepe, Di Benedetto and Tabuada 2010)

**Sources:** `pola2010symbolic` (Systems & Control Letters 59(6), 2010; read in full as
arXiv:0903.0361v3, whose numbering is used here), Defs. 4.2 and 5.1, Thms. 5.2, 5.5, 5.6, Prop. 5.3,
Alg. 1. Stability bounds: `xie2021scalability`, Lemma 2 (Halanay's inequality with an input;
`halanay1966differential`, `chaillet2023iss`). Example: `pola2015symbolic`, Sec. 7. Theory register
[R-0151](../theory/R-0151.md).
**Code:** {mod}`ddma.methods.time_delay` ({class}`~ddma.methods.time_delay.DelaySystem`,
{func}`~ddma.methods.time_delay.halanay_certificate`,
{func}`~ddma.methods.time_delay.build_delay_symbolic_model`); reproduction
`reproductions/rnc2015_pola.py`; tests `tests/test_time_delay.py`.

Catalogue entry #60 of the [abstraction-methods plan](https://claude.ai/artifact/1pe6XfVMirekhkQQ3acG2s),
wave 10. It extends [Pola, Girard and Tabuada 2008](pola2008approximately.md), which has no delays.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because no shared benchmark has a time delay, and no other method in ddma accepts one.

## Problem

$\dot x(t) = f(x(t), x(t - d_1), \dots, x(t - d_p), u(t - r))$: the future depends on where the state was during the
last $\Delta = \max_i d_i$ time units. Knowing $x(t)$ is not enough, so a grid of points $x$ is not a model of this
system. Its state is the **history** $x_t : [-\Delta, 0] \to \mathbb R^n$, $x_t(s) = x(t + s)$, an element of a space with
infinitely many dimensions.

## Assumptions

- $f$ is continuously differentiable, the input is held over periods of length $\tau > 2 \Delta$, the input set $U$ is a box.
- The system forgets its past: two solutions satisfy $\|x_t - y_t\| \le \beta(\|x_0 - y_0\|, t) + \gamma(\|u - v\|)$ (incremental
  input-to-state stability). The source assumes $\beta$ and $\gamma$, or a Lyapunov-Krasovskii functional.
  ddma computes them from bounds on the Jacobians that the caller states: in each row the decay
  $a_i$ of the undelayed part must exceed the size $b_i$ of the delayed part. Then
  $\beta(\rho, t) = \rho e^{-\lambda \max(t - \Delta, 0)}$ with $\lambda = \min_i \lambda_i$,
  $\lambda_i = a_i - b_i e^{\lambda_i \Delta}$, and $\gamma(\rho) = \rho \max_i c_i / (a_i - b_i)$.
- The Jacobian bounds hold on a ball that no solution leaves (checked).

A system can forget its past without $a_i > b_i$ in any scaling; then this certificate does not apply.

## Abstraction and relation

A history is read at $N + 2$ equally spaced times, each value is rounded to the lattice $2 \theta \mathbb Z^n$, and the points
are joined by straight lines. The finite model starts at the rounded initial history. For every symbolic input it solves
the equation for one period and rounds the result, until nothing new appears (Algorithm 1). With $h = \Delta / (N + 1)$ and
$M$ a bound on $|\ddot x|$ the rounding costs $\Lambda = h^2 M / 8 + \theta$. If

$$\beta(\varepsilon, \tau) + \gamma(\omega) + \Lambda \le \varepsilon$$

($\omega$: distance from the symbolic inputs to any input), the relation $\{(x, q) : \|x - q\| \le \varepsilon\}$
(largest difference over the history) is an approximate bisimulation. In ddma: kind `alternating_simulation`, model on
the left, two-sided if `omega` is given and the delays are known.

## Main results (R-0151)

- (Item 4.) The relation above; the model is finite (Thm. 5.5). The algorithm is published. The source proves the relation
  for a larger model, all rounded reachable histories (Thm. 5.6), with a gap; for the output of the algorithm ddma proves it
  with the same argument.
- (Item 5, ddma.) Delays that are unknown and vary in given ranges: the model uses the middle of each range and the difference is
  paid in $\varepsilon$. Controllers transfer; the bisimulation is lost. `pola2015symbolic` treats such delays with extra
  labels in the model.
- (Item 6, correction.) Theorem 5.2 is false as stated, see "Known issues".

## Guarantee

`new_unproven`: the published algorithm with ddma's proofs of R-0151, all elementary (the relation for the algorithm's output, bounds on size and
curvature, the smaller rounding term, unknown delays). The numerical solution of the delay equation is not certified: its error is estimated
by halving the step, unless the caller gives a bound. An initial history given as a function is compared with its spline at 2001 times.

## Use

```python
import numpy as np
from ddma import reach_avoid
from ddma.core import Box, label_balls, tracking_controller
from ddma.methods.time_delay import DelaySystem, build_delay_symbolic_model, halanay_certificate

# x' = -3 x + sin(x(t - 0.2)) + u
system = DelaySystem(lambda x, xd, u: -3 * x + np.sin(xd[:, 0]) + u, 1, Box([-1], [1]), [0.2])
cert = halanay_certificate(system, ([[-3]], [[-3]]), ([[[-1]]], [[[1]]]), ([[1]], [[1]]))
model = build_delay_symbolic_model(
    system, cert, tau=1.0, inputs=np.linspace(-1, 1, 11)[:, None], N=3, theta=0.005
)
goal = label_balls(model.relation().witness, {"goal": model.history_box(Box([0.2], [0.4]))})
controller = tracking_controller(model, reach_avoid(model, goal.mask("goal")))
```

A set of points becomes a set of histories: `history_box` asks that the whole last piece of the trajectory lies in the box.

**Input delay.** An input that takes $r$ time units to arrive must be chosen $r$ earlier. The controller then has to run ahead on
the symbolic model, which is deterministic, and cannot react to the measured state in between. The guarantee of a model with
`input_delay` says so.

## Complexity

One solution of the delay equation per state and symbolic input. The number of states does not depend on a grid of
$\mathbb R^{n(N+2)}$, only on what is reached. For large $\tau$ the histories at the end of a period hardly depend on
the state before, and there are few of them.

## Known issues

- **Theorem 5.2 is false as stated** (MAJOR for the theorem, no effect on Algorithm 1). The symbolic states may be any
  countable set near the *reachable* histories. The proof then uses that the successor of a symbolic state is
  reachable, but a symbolic state need not be reachable itself. For $\dot x = -x + u$, $U = [0, 1]$, started at 0, the only symbolic state
  allowed as the start can be one that ends slightly below 0; its successor is negative too, every other symbolic state lies above, and the model is stuck where
  the system is not. The proof of Theorem 5.6 has the same gap for its set of states (5.11). The theorem still holds if
  $\beta(h^2 M / 8 + \theta, \tau) \le (N + 1) \theta$ (R-0151); the other case is open. `pola2015symbolic` allows wider transitions, which closes the gap.
- The inputs $[U]_{2\lambda}$ (multiples of $2 \lambda$ in $U$) need not be within $\lambda$ of all of $U$:
  $U = [0, 1]$, $\lambda = 0.3$ gives $\{0, 0.6\}$, and 1 is 0.4 away. {func}`~ddma.methods.time_delay.cover_inputs` uses
  a grid that covers $U$; {func}`~ddma.methods.time_delay.source_input_lattice` gives the source's points with their real distance.
- Minor: Algorithm 1 returns $[U]_{\lambda_U}$ where it used $[U]_{2 \lambda_U}$; the last spline function is defined on $[b - r, b]$
  for $[b - h, b]$.
- In the example of `pola2015symbolic`: the printed lattice $\theta_{\mathcal X} = 0.04$ violates the paper's condition (5.4) (0.198 against
  0.12), while 0.004 satisfies it. The printed strategy gives the printed states if the lattice step is 0.004 and the
  input is $1 + 0.0005 k$; the text does not mention the 1. Fig. 1 shows a different strategy than the printed one.

## Reproduction

`reproductions/rnc2015_pola.py` (quick tier). The 2010 paper has no numerical example in the arXiv version; the example of the
2015 paper is
$\dot x_1 = -8 x_1 + \tanh(x_2(t - d))$, $\dot x_2 = -9 x_2 + \sin(x_1(t - d)) + \cos(x_2) u(t - 10)$, $d(t) \in [0.001, 0.01]$, $\tau = 2$.

| | authors | ddma |
|---|---|---|
| bound on $\lvert \ddot x \rvert$, their formula | 993.8845 | 993.87 |
| printed states of the strategy | 14 states | 13 within 0.6 lattice steps, one 1.2 off |
| $\beta(1, \tau)$; $\gamma(1)$ | 0.496; 13.56 | $10^{-6}$; 0.136 |
| precision $\varepsilon$, delay unknown | 0.12 | 0.0080 (11 states), 0.0045 (76 states) |
| precision $\varepsilon$, delay 0.01 | | 0.0047, 0.0012 |
| time for the whole model | 203,215 s (estimate; model with labels for the delay) | under 5 s (no such labels) |

The authors' bounds hold for inputs up to 0.3 around 0 and delays that change slowly; ddma's hold for $\|x\| \le 0.5$ and inputs in $[0.7,
1.3]$, the ones the strategy uses, and for any measurable delay in the range. (The input set of the papers contains 0; ddma's proof does not need that.) The goal sets of the example are 0.005 wide, so $\varepsilon = 0.12$ says nothing about them. With the
delay known, ddma certifies reaching $[0.01, 0.015] \times [0.1, 0.15]$ after one period and staying there at the sampling instants (and during the last
0.01 before each); with the delay unknown, $\varepsilon = 0.0039$ is still too large.

## Open

- A sharper treatment of unknown delays: the error is now a worst case over jumps of the delay at any speed.
- Delays larger than half a period ($\tau \le 2 \Delta$).
- Distributed delays, which the source allows.
- Certified solutions of the delay equation.
- Systems that do not forget their past everywhere (the authors treat possibly unstable time-delay systems in an ECC 2019 paper, not read).
- MATLAB parity.
