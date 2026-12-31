# Predictive control of heat-like equations with limits (Dubljevic et al. 2004)

**Source:** `dubljevic2004predictive` (ACC 2004, 254-260; read in full on 2026-12-31 through a web reader, from the open copy of the conference proceedings), Eqs. 13-45. The journal version (IJRNC 16, 2006, 749-772, [doi](https://doi.org/10.1002/rnc.1097)) could be read by its abstract only.
Theory register [R-0403](../theory/R-0403.md) and [R-0346](../theory/R-0346.md).
**Code:** {mod}`ddma.methods.slow_fast_planning` ({class}`~ddma.methods.slow_fast_planning.ReactionRod`, {class}`~ddma.methods.slow_fast_planning.KeptPatterns`,
{func}`~ddma.methods.slow_fast_planning.propose_inputs`, {class}`~ddma.methods.slow_fast_planning.LimitPlanner`); reproduction `reproductions/acc2004_dubljevic.py`; tests `tests/test_slow_fast_planning.py`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because the state is a whole temperature profile, while the shared tasks are about systems with a few state variables. The reproduction compares the three controllers of the source with the proven one.

## Problem

A rod is held at 0 at both ends. A chemical reaction heats it, so the zero state is unstable. Two actuators inside the rod bring it back, and the temperature at one point must never fall below −0.035.

The profile is a sum of patterns $\sin(kz)$ that do not mix. The first one grows like $e^{0.66 t}$, the second shrinks like $e^{-2.34 t}$, the third like $e^{-7.34 t}$, and so on. A controller can only compute with finitely many. What may it leave out?

## What the source does

Predictive control with the two slowest patterns, in three versions:

| the limit is read from | equations | end of the plan | lowest temperature, 50 patterns | the equation itself |
|---|---|---|---|---|
| the two slow patterns | 40-41 | slow patterns at 0 | −0.0643 | −0.0651 |
| the two slow patterns | 40-41 | free | −0.0413 | −0.0420 |
| all 50 patterns | 42-43 | slow patterns at 0 | −0.0350 | −0.0358 |
| all 50 patterns | 42-43 | free | −0.0350 | −0.0357 |
| the slow ones, and the present fast ones without new inputs | 44-45 | slow patterns at 0 | −0.0843 | −0.0843 |
| the slow ones, and the present fast ones without new inputs | 44-45 | free | −0.0343 | −0.0347 |

The first version breaks the limit, as in the source's Fig. 2, because the actuators are close to the point and act on many fast patterns at once. The last column counts all patterns and all times. There the second version, too, misses the limit by a little: 50 patterns are not the whole rod.

The third version depends on the end of the plan. The source ends the plan of the first version with both slow patterns at 0 and does not say what it does in the others. With this end the third version fails in our runs, and often finds no plan.

## What ddma adds

An error for everything that is left out, and a proof.

1. **Small system** ({class}`~ddma.methods.slow_fast_planning.KeptPatterns`). Keep $n$ patterns, and replace all others by the last $N$ inputs. Every growing pattern must be kept. The largest error at the point is proven:

   | patterns kept | last inputs | largest error |
   |---|---|---|
   | 2 | 0 | 7.0757 |
   | 50 | 0 | 0.5381 |
   | 50 | 1 | 0.0041 |
   | 40 | 2 | 0.0014 |

   The limit is only 0.035 away from 0. So two patterns alone can't prove anything, and 40 patterns with two inputs can.
2. **Narrowed limits.** The small system must stay above −0.035 + 0.0014 = −0.0336.
3. **A safe end** ({func}`~ddma.methods.slow_fast_planning.settling_end`), a set that a simple feedback never leaves.
4. **Proven plans.** {class}`~ddma.core.PlanningController` checks each plan and uses the old one when there is no new one.

The run stays above −0.0335 at all times and goes to 0. The proof covers every sampling instant, for ever. The times in between are bounded for this run afterwards ({meth}`~ddma.methods.slow_fast_planning.ReactionRod.between`).

```python
import numpy as np
from ddma.core import Box, PlanningController, small_system
from ddma.methods.slow_fast_planning import (
    LimitPlanner,
    ReactionRod,
    ReactionState,
    narrowed_limits,
    settling_end,
)

rod = ReactionRod(
    diffusivity=1,
    reaction=1.66,
    length=np.pi,
    period=0.001,
    actuators=(np.pi / 3, 2 * np.pi / 3),
    strengths=(4, 4),
    points=(1.156,),
    input_space=Box([-10, -10], [10, 10]),
)
small = small_system(rod, patterns=40, memory=2)
small.error  # 0.0014
end = settling_end(small, -0.035, 2)
planner = LimitPlanner(small, -0.035, 2, 60, end, room=2e-4)  # plans of 60 steps
control = PlanningController(
    small.system, planner, end, narrowed_limits(small, -0.035, 2), rule="boxes"
)
x = ReactionState(np.array([0.08, 0.001]) * np.sqrt(np.pi / 2))  # 0.08 sin z + 0.001 sin 2z
u = control.act(small.state(x))
x = rod.step(x, u)
```

## Limits

- The equation is linear and exact, and the profile is measured. There is no disturbance.
- Actuators act at points; the source uses a small width and does not give it.
- Limits hold at chosen points, not at every point of the rod.
- A plan of 60 steps with 44 states takes about 0.1 s, its check about 1 s.

## Not reproduced

The source gives no holding time, no numbers for its curves and no scale for its time axes, so its figures can't be compared point by point. We hold inputs for 0.001. Its actuator profile, $1/\mu$ on an interval of length $2\mu$, has the integral 2, which is used here. With the integral 1 and plans that end with the slow patterns at 0, the lowest temperatures of the equation are −0.062, −0.0353 and −0.083, much like above. With a free end no version comes near the limit (−0.006).

## Related work

- Dubljevic et al. 2005 ([Computers and Chemical Engineering 29](https://doi.org/10.1016/j.compchemeng.2005.05.008)) use the same idea for a nonlinear reaction. Not built: ddma has no proven error for it.
- El-Kebir et al. 2023 ([doi](https://doi.org/10.1016/j.ifacol.2023.10.105)) tighten output limits of nonlinear equations by an error of the linear, discretized model (read by abstract).
- For large systems with finitely many states: Löhning et al. 2014 ([doi](https://doi.org/10.1016/j.jprocont.2014.07.006), title and references only), [Lorenzetti et al. 2022](https://arxiv.org/abs/2012.03384), [Köhler et al. 2026](https://arxiv.org/abs/2511.03002).

Searched on 2026-12-31: the papers that cite the 2006 version (OpenAlex, titles), later papers of the authors, and six web searches. No correction of the source was found. Limits narrowed by a proven error are a known idea, so nothing here is claimed to be new.
