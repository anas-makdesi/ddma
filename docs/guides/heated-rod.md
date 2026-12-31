# A heated rod: a system with infinitely many states

One end of a rod is held at 15 or 25 degrees, chosen once per period. No heat leaves through the other end. Can we keep the far end near 20 degrees for ever? The state is a temperature for *every point* of the rod, so no grid on the states is possible. But most of that information is forgotten quickly.

## From the rod to a small system

```python
from ddma.core import HeatedRod, small_system

rod = HeatedRod(length=1.0, diffusivity=0.1, period=1.0, temperatures=(15, 25), inputs=[15, 25])
small = small_system(rod, memory=2)
small.system.n_x  # 3 states
round(small.error, 3)  # 0.075 degrees
```

The temperature profile is a sum of patterns $\sin(\mu_k x / L)$ with $\mu_k = (k + \tfrac12)\pi$. In one period the slowest pattern keeps 78 % of its size, the next one 11 %, the one after that 0.2 %. So the small system keeps

- one number $a$ for the slowest pattern, and
- the last two inputs $v_1$ (newest) and $v_2$, which say what the fast patterns look like now.

ddma measures all temperatures from the middle of the range, here 20, so the inputs are $\pm 5$:

$$a^+ = 0.7813\,a + 0.2784\,u, \qquad \hat y = a - 0.2277\,v_1 - 0.0405\,v_2 .$$

*By hand.* The rod was at 20 degrees everywhere and then the end was held at 25 for two periods: $a = 0 \to 1.392 \to 2.480$. So $\hat y = 2.480 - 0.2277 \cdot 5 - 0.0405 \cdot 5 = 1.138$: the far end is at 21.14 degrees.

What is ignored is what is left of the fast patterns from two periods ago. At the start a pattern is at most $\frac4\pi \cdot 5 = 6.37$ degrees large, and it has shrunk twice:

$$\varepsilon = 6.37 \cdot (0.1085^2 + 0.0021^2 + \dots) = 0.075 .$$

With three inputs the error is 0.0081. `small_system(rod, precision=0.01)` finds the shortest memory by itself. The proofs are short and elementary (R-0263, and R-0388 and R-0389 for the next sections, in the [register](../theory/index.md)). `points=` chooses other places on the rod; the bound 0.075 holds at every point.

## From the small system to a controller

`small.as_abstraction()` is the relation between the rod and the small system. The small system has one state that is a range and others that are exact values. {func}`~ddma.methods.product_grid.product_grid` makes cells for this: intervals for $a$, exact values for the inputs.

```python
from ddma.core import compose
from ddma.methods.product_grid import product_grid

grid = product_grid(small.system, 200)  # 200 intervals x 2 x 2 = 800 cells
chain = compose(small.as_abstraction(), grid.as_abstraction())
```

A controller for the cells then works on the rod, if the goal is made harder by the error. The script `examples/heated_rod.py` does all steps:

| cells of $a$ | inputs kept | cells | error | proven range |
|---:|---:|---:|---:|---:|
| 200 | 2 | 800 | 0.0750 | 20 ± 0.3743 |
| 200 | 3 | 1,600 | 0.0081 | 20 ± 0.3297 |
| 1000 | 3 | 8,000 | 0.0081 | 20 ± 0.2024 |

A second computation of the rod, with finite differences instead of patterns, ran 100 times with the last controller. All runs reached the set where the controller works, and then stayed within 0.1920 degrees.

## Another equation, another rule

`small_system` asks a *rule*. {class}`~ddma.core.SlowPatterns` is the default for a rod. It reads only the numbers in {class}`~ddma.core.PatternExpansion`: how fast each pattern shrinks, how the input moves it, how large it can be. For the [flow through a pipe](pipe.md) the default is {class}`~ddma.core.LastInputs`, with error 0. An equation of your own needs the methods `patterns`, `warmed_up` and `pattern_state`, or its own rule:

```python
class MyRule:
    name = "my rule"

    def reduce(self, equation): ...  # returns a ddma.core.SmallSystem


# small_system(equation, MyRule()), or as the default:
# register_small_system_rule(MyEquation, MyRule)
```

## A heater that is wrong, and few thermometers

`heater_error=0.5` says that the heated end may be up to 0.5 degrees hotter or colder than its input, and that this error may change at any time.

```python
from ddma.core import see_small_system

rod = HeatedRod(1.0, 0.1, 1.0, (15, 25), inputs=range(15, 26), heater_error=0.5)
small = small_system(rod, memory=2)
round(small.error, 3)  # 0.212 = 0.075 + 0.137
```

*By hand.* The error moves the slowest pattern by at most $0.2784 \cdot 0.5 = 0.139$ per period. This is now an unknown disturbance of the small system. Through the fast patterns it adds at most $(\frac4\pi - 1) \cdot 0.5 = 0.137$ at the far end, over all periods together. This is added to the error.

Nobody sees the size $a$ of the slowest pattern. Without a thermometer only the inputs are known, and the errors of the heater add up to $0.139 / (1 - 0.7813) = 0.637$. A thermometer at the far end that is wrong by up to 0.1 shows $a$ up to $0.1 + 0.075 + 0.137 = 0.312$:

```python
blind = see_small_system(small)
seen = see_small_system(small, points=[1.0], reading_error=0.1)
blind.slow_error, seen.slow_error  # 0.637 and 0.312
```

`seen.system` is an ordinary linear system for what the controller knows: the estimate and the last inputs. `seen.as_abstraction()` relates the rod *together with its estimator* to it, so `product_grid`, `compose` and `ddma.safety` work as before. During a run, `estimate = seen.start(past_inputs, reading)` and `estimate.observe(u, reading)` keep the estimate; the guarantee counts from the moment at which `estimate.ready` is true.

How far from 20 degrees can the far end get (inputs 15, 16, ..., 25; 200 intervals for the estimate; `examples/seen_rod.py`)?

| what the controller uses | error of $a$ | proven range | ready |
|---|---:|---:|---|
| the whole profile | 0 | 20 ± 0.580 | at once |
| no thermometer (`error=0.65`) | 0.650 | 20 ± 0.938 | after up to 23 periods |
| the thermometer for the start only (`gain=0`) | 0.637 | 20 ± 0.925 | at once |
| the thermometer at every step | 0.312 | 20 ± 1.760 | at once |

The last row has the best estimate and the worst range. An estimate that follows every reading also jumps with every reading error, here by up to 0.694 per period, and the grid must be ready for every jump. In this rod the start fades by itself, so the thermometer helps most at the start. `gain=` sets how much a reading corrects the estimate. When the heater error is small, the default gain is 0, and the default error is then what one reading leaves open, so the estimate is ready with its first reading. A smaller `error=` is possible after a longer wait.

## What is assumed

- The equation and its constants are exactly true. Of unknown disturbances only the error of the heater is built in, and its limit must be true.
- The last inputs are known. A rod with an unknown past has to be driven for `memory` periods first.
- The size of the slowest pattern is known from the whole profile, or estimated from thermometers whose largest error is true. Every reading must arrive.
- The range holds at the sampling instants.
- Rounding errors are not bounded.

This is Python only, and not in the [comparison](comparison.md): no benchmark there has infinitely many states.
