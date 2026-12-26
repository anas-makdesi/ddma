# How long until an event-triggered controller measures again? (Sharifi Kolarijani and Mazo 2018)

**Source:** Sharifi Kolarijani and Mazo, *Formal traffic characterization of LTI event-triggered control systems*, IEEE Transactions on Control of Network Systems 5(1), 2018 (`sharifikolarijani2018formal`, read as arXiv:1503.05816v3), with two remarks of the later chapter `mazo2018abstracted`.
Theory register [R-0277](../theory/R-0277.md).
**Code:** {mod}`ddma.methods.event_cones`; reproduction `reproductions/tcns2018_sharifikolarijani.py`; tests `tests/test_event_cones.py`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because it computes no controller: it predicts when a loop that is already designed measures its state, and there is no input left to choose.

## Problem

A controller holds its input and measures the state again only when the state has moved too far. On a shared network one wants to know beforehand: after a measurement, how long until the next one?

## Assumptions

- A linear plant $\dot\xi = A \xi + B u$ without disturbance, $u = K x$, where $x$ is the state measured last. The full state is measured.
- The state is measured again as soon as a quadratic condition in $(\xi, x)$ holds. In the source: $|x - \xi|^2 \ge \alpha |\xi|^2$.
- Every state triggers within a known time $\bar\sigma$, or the loop measures at the latest after a given time (`cap`).

## Idea

After the time $\sigma$ the state is $\Lambda(\sigma) x$, linear in $x$. So $x$ and $2x$ and $-x$ wait equally long: only the direction counts. The cells are therefore **cones** that meet at the origin, and not boxes. Per cone $R_s$ the model knows

- an interval $[\underline\tau_s, \bar\tau_s]$ that contains the waiting time $\tau(x)$ of every $x \in R_s$;
- the cones in which the state can be at the next measurement.

*Example.* $\dot x_1 = x_2$, $\dot x_2 = -2 x_1 + 3 x_2 + u$, $u = x_1 - 4 x_2$ held, $\alpha = 0.05$, 20 cones of 18 degrees. The state $(1, -0.05)$ lies in cone 6, whose interval is $[0.1730, 0.2415]$ seconds. It is measured again after 0.1812 s, at $(0.972, -0.274)$. There $|x - \xi|^2 = 0.0510$ and $0.05\, |\xi|^2 = 0.0510$, as the condition says.

## Abstraction and relation

One step goes from one measurement to the next, so its length is decided by the state. The loop is simulated by the model (relation kind `simulation`, concrete system on the left), and the waiting time lies in the interval of the cone (output match `inclusion`). With one number for all cones this is the source's approximate simulation with $\epsilon = \max_s (\bar\tau_s - \underline\tau_s)$ (Thm. 3), {attr}`~ddma.methods.event_cones.ConeModel.precision`.

{meth}`~ddma.methods.event_cones.ConeModel.timed_automaton` writes the same model as a timed automaton: a location per cone, one clock, and arrows that may be taken while the clock lies in the interval. {func}`ddma.methods.timed_automata.check` then answers questions such as "does every measurement come within 0.32 s?".

## Guarantee

Status: published (Lemmas 1 to 3, Thms. 1 to 3); the changes below are elementary (R-0277). Not certified: rounding (margins are estimates), and that the matrices are exact.

## Use

```python
from ddma.methods.event_cones import HeldLinearLoop, cone_model, planar_cover

loop = HeldLinearLoop.relative_error(
    A=[[0, 1], [-2, 3]], B=[[0], [1]], K=[[1, -4]], alpha=0.05
)
model = cone_model(loop, planar_cover(10), longest=1.0)
model.interval_of([1.0, -0.05])  # (0.1730, 0.2415)
model.precision  # 0.1133
model.average_waiting_time()  # bounds on the long-run average, for every start
automaton = model.timed_automaton()
```

For three or more state variables use {func}`~ddma.methods.event_cones.faces_cover`; the matrix inequalities then need cvxpy.

## Where ddma departs from the source

- **Bounds from above.** The source asks that the condition holds at *all* times from $\bar\tau_s$ to $\bar\sigma$ (Thm. 2). ddma asks for the one time $\bar\tau_s$. That is enough, since the wait ends the *first* time the condition holds, and it gives smaller bounds.
- **Two state variables.** The matrix inequality with one multiplier is replaced by an equivalent formula, so no solver is needed.
- **Rest of the polynomials.** ddma bounds it by a formula. The source needs a maximum over all times, (16), and does not say how it is found.
- **Three or more state variables.** The source's cones come from angles; ddma uses cones over small boxes on the faces of a cube.
- **Next cones.** Cones that only touch at a border count. The later chapter leaves these out (Remark 10.7). In the example both give the same arrows.

## Reproduction

`reproductions/tcns2018_sharifikolarijani.py` (quick tier, about 12 s). The source prints the two precisions; everything else is read off its figures.

| | source | ddma |
|---|---|---|
| Fig. 2, upper bounds of 10 cones | 0.12, 0.11, 0.12, 0.14, 0.18, 0.25, 0.32, 0.32, 0.21, 0.15 | the same ten with Thm. 2 as printed; 0.118, 0.108, 0.117, 0.137, 0.173, 0.242, 0.319, 0.316, 0.202, 0.143 with ddma's |
| Fig. 2, lower bounds | 0.107, 0.106, 0.107, 0.116, 0.136, 0.172, 0.241, 0.201, 0.142, 0.117 | 0.107, 0.106, 0.108, 0.117, 0.136, 0.173, 0.241, 0.202, 0.143, 0.117 (rounded down) |
| precision with 20 cones | 0.119 | 0.1133 |
| Fig. 4, upper bounds of 98 of 100 cones | | 97 equal with Thm. 2 as printed, cone 75 differs |
| precision with 200 cones | 0.021 | 0.0134 |
| Fig. 5, 32 waiting times of a run | initial state not printed | within 0.003 from the best start |
| Fig. 6, possible next cones | 38 arrows | the same 38 and two more |
| timed automaton | 20 locations | 20 locations, 40 arrows |

ddma's intervals for 20 cones touch the true shortest and longest waits up to $10^{-5}$ s.

## Known issues of the source

- **Fig. 6 lacks two arrows**, from cone 6 to cone 6 and from 16 to 16. The state $(1, -0.05)$ of the example above starts and ends in cone 6. A schedule made from the figure would not expect that.
- **One bound in Fig. 4 is too small.** For cone 75 of 100 it is 0.27, but the state $(\sin 0.74\pi, \cos 0.74\pi)$ on its border waits 0.2702 s. The likely reason is the tolerance of the solver. With the next step, 0.28, the precision is 0.024 and not 0.021.
- **(20) uses the wrong part of a piece of time.** For $\bar\tau$ inside the piece $[jh, (j+1)h]$ the matrices should cover $[\bar\tau, (j+1)h]$, but they cover $[jh, jh + (j+1)h - \bar\tau]$. For $h = 0.01$ and $\bar\tau = 0.247$ these are the times 0.240 to 0.243 in place of 0.247 to 0.250. The bounds stay right, because the condition then holds already at $jh$, but they are too large by up to $h$. This is why all upper bounds of Figs. 2 and 4 are multiples of 0.01. The chapter repeats the formula (Lemma 10.3).
- **(21) has a maximum where a minimum is needed.** The allowance $\bar\nu$ for what the polynomial leaves out must hold at every time. With the maximum, Thm. 2 can call 0.1 s an upper bound where every state waits 1/3 s (example in [R-0277](../theory/R-0277.md)). The paper's numbers are not affected: there the polynomial leaves out almost nothing. The chapter repeats it, (10.19).

## Not reproduced

The initial state of Fig. 5 is not printed. The journal version was not compared with the arXiv version. The two cones at the ends of Fig. 4 cannot be read.

## Open

- Several loops that share a network, with a schedule computed from their timed automata (`mazo2018abstracted`): this is a game on timed automata, which ddma does not have.
- Disturbances. MATLAB parity.
