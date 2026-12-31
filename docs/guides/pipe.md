# Flow through a pipe

Water flows at 1 m/s through a pipe of 100 m. Every 25 s you choose with which of two temperatures it enters. What can you promise about the water that leaves? The state is a temperature for *every point* of the pipe, as for the [heated rod](heated-rod.md). But here nothing mixes: what leaves now entered 100 s ago, so it is your choice from four periods ago.

```python
from ddma.core import PipeFlow, small_system

pipe = PipeFlow(length=100, speed=1, period=25, inputs=[15, 60])
small = small_system(pipe)
small.system.n_x, small.error  # 4 states (the last four choices), error 0.0
```

With two temperatures there are $2^4 = 16$ lists of four choices, and that is the whole finite model:

```python
from ddma.core import compose
from ddma.methods.product_grid import product_grid

grid = product_grid(small.system, ())  # exact values only, so no intervals: 16 cells
chain = compose(small.as_abstraction(), grid.as_abstraction())
```

It is the model that ddma also uses for [inputs that arrive late over a network](../methods/zamani2018symbolic.md): the choices on their way are the state. Because the error is 0, a goal at the sampling instants carries over as it is. `points=` chooses other places in the pipe, `inputs=Box([15], [60])` allows every temperature in between.

## When the travel time is not a whole number of periods

Make the pipe 110 m long. The way takes 110 s, that is 4.4 periods:

```python
pipe = PipeFlow(length=110, speed=1, period=25, inputs=[15, 60])
pipe.travel_periods()  # Fraction(22, 5)
pipe.delays  # (5,)
```

ddma does not round this away. In every period of 25 s the outlet shows

- the choice from **five** periods ago in the first 0.4 · 25 = 10 s, and
- the choice from **four** periods ago in the other 15 s.

At the sampling instants it is always the one from five periods ago. So the small system has five states (32 lists), and its error at the instants is again 0. What happens between the instants depends on the goal.

**One point: nothing to do.** Once the last choices have filled the pipe, every value that a point shows between two instants is also its value at one of these two instants. "The outlet stays below 50 degrees" at all instants means at all times.

**Several points together: look at the later moments too.** Take a tap at 50 m and one at the outlet, and the goal "exactly one of them is hot".

| pipe | the taps show the choices from | goal kept at the instants | goal kept at all times |
|---|---|---:|---:|
| 100 m | 2 and 4 periods ago | from 4 of 16 states | from 4 |
| 110 m | 2 and 5, after 10 s 2 and 4 | from 8 of 32 states | from **none** |

*By hand, 100 m.* The choices from 2 and 4 periods ago must differ now, and those from 1 and 3 periods ago differ at the next instant. That leaves $2 \cdot 2 = 4$ of the 16 lists, and the pattern hot, hot, cold, cold goes on for ever.

*By hand, 110 m.* The choice from 2 periods ago would have to differ from the one 5 periods ago and, 10 s later, from the one 4 periods ago. With only two temperatures these two are then equal, in every period, so all choices are the same, and both taps are equal.

To ask for the later moment, use that the water moves 10 m in 10 s: what the taps show 10 s after an instant, the points 10 m before them show at the instant.

```python
both = pipe.seen_at([50, 110, 40, 100])  # the taps now, and the taps 10 s later
small_system(both).system.C.shape  # (4, 5)
```

A goal about these four outputs covers the whole period here, because the taps change only at the instants (50 m is exactly two periods away) and 10 s after them. In general each point has its own moment. And if a tap is so near the inlet that a point would lie at 0 or before it, look from the next instant instead: 10 s after an instant is 15 s before the next one, so taps at 10 m and 50 m need the points 25 m and 65 m (describe the pipe longer if necessary; what lies behind a tap does not change it).

The script `examples/pipe.py` computes the table and checks it with pieces of 1 m that move every second: with the controller for the instants, the goal is true at all instants but only in 80 % of the seconds.

## What is assumed

- The speed is constant and known. Nothing mixes, and no heat is lost on the way.
- The last choices are known. A pipe with an unknown content has to run for as many periods as `small.memory` first.
- The guarantee speaks of the sampling instants; the two rules above say what this means in between.
- When the travel time is exactly a whole number of periods, the new water arrives exactly at the instant and counts as arrived. If the water is a little slower than stated, a reading at the instant still shows the choice before it. An uncertain speed is not built in yet.

Whole numbers are recognised from the numbers as you write them: 0.3 m at 0.1 m/s are exactly 3 s. Computed numbers have small rounding errors, so a travel time within a relative $10^{-12}$ of a whole number of periods counts as whole. If you give all numbers as whole numbers or `Fraction`, nothing is rounded.

The proofs are short and elementary ([R-0391](../theory/R-0391.md)); that a flow is a delay is textbook material (Karafyllis and Krstic 2014, `karafyllis2014relation`, Theorem 3.1). This is Python only, and not in the [comparison](comparison.md): no benchmark there has a whole profile as its state.
