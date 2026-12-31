# Data that keeps arriving

A system that runs produces new transitions all the time. ddma lets a result built from
data say **which data it rests on**, tells you **what new data do to it**, and offers **one
update step** through model, abstraction and controller (core requirement 12, CR-11).

## Which old results survive new data

Every guarantee can record a *data basis*: the transitions it used (as fingerprints, so a
later data set can be checked against them) and how results of its kind respond to more
data. Two responses are registered (an open registry, `register_data_response`):

| Response | Meaning | Example |
|---|---|---|
| **tightens** | more transitions can only shrink the model, so a result proven with the old model still holds with the new one, and can only improve | the worst-case models from given bounds: their bounds on a cell are a minimum (upper bound) and a maximum (lower bound) over the data points (Makdesi, Girard and Fribourg 2024, ADHS, eqs. (7)-(10); TAC 2024, Prop. 3: the map of the union of two data sets is the intersection of their maps) |
| **changes** | the result must be recomputed once its data change | bounds or confidence levels estimated from the data (TAC 2024, Sec. IV) |

Why the first row keeps old results: if every successor box of the new model lies in the
corresponding box of the old one, a set that one input per cell keeps inside under the old
model is still kept inside under the new one [elementary]. So the old safe set stays safe
and the new largest safe set contains it; Algorithm 1 of the ADHS 2024 paper uses this to
add cells only.

For the variants whose cell bounds come from a linear program (`lin_growth`, `lin_mono`)
the LP is solved again after an update; its value is exact only up to the solver's accuracy,
so ddma keeps the tighter of the old and the new bound (before CR-11 a re-solved bound could
come out looser, finding F-146).

Why the second row does not: an estimated bound is not a function of the data that only
shrinks. For instance, on $y = \sin(3z)$ with $z$ uniform on $[-1, 1]$ and noise uniform on
$[-0.05, 0.05]$ (data seed 0, LP seed 1, 5,000 LP pairs), the disturbance bound estimated by
the TAC method (Sec. IV, eq. (33): a maximum over pairs of the second half of the data) is
0.46 with 200 data points and 0.60 with 4,000, and the derivative bounds of the LP (32) move
too. Other draws can move it the other way. Either way the old bound had only probabilistic
support, and a safe set certified with it is not covered by the new model. A confidence
level $1 - \beta$ is also a statement about one draw of independent data; data recorded
along the closed loop, where each input depends on earlier data, are not independent
draws.

The rule {func}`ddma.core.after_update` applies (decided with Anas on 2026-12-16: keep and
grow where proven) walks the chain of guarantees of a result and
gives:

- **unchanged** when the new data hold exactly the transitions the result used, or when the
  result rests on no data (deterministic, no estimated assumption, no recorded data);
- **holds** when every guarantee of the chain that rests on data has response *tightens*, all
  its transitions are still in the new data, the chain's confidence is 1 and no assumption
  of the chain was estimated from data;
- **to recompute** otherwise, with one reason per guarantee; also when a chain holds with a
  confidence level or rests on estimated assumptions but records no data.

For a system that changes while it runs, a result also has an end: after it the answer is **to
recompute**, whatever the data say. With a limit on the change (`change=`), a result that names no
end is to recompute as well ({doc}`changing-systems`).

Bounds estimated from data must be recorded as estimated
({func}`ddma.core.estimated_bounds_assumptions`); bounds passed to a model as plain numbers
are read as given. A recomputation that needs
  independent draws must use data that are independent draws ({doc}`data`).

```python
from ddma.core import after_update

v = after_update(controller.guarantee, all_data)  # all_data = old.extend(new)
v.state, v.reasons
```

These models record the data they have learnt (`model.data_basis`), and their guarantees
carry them, so the guarantee of every abstraction and controller built on them does too.
{class}`ddma.BoundedDerivativeModel` and the two sampled abstractions record transitions
(state, input, successor). The three maps record their own rows (z, r): these are
transitions only when z is the state and input and r the successor, in this order. A map
fitted on anything else (r = x' - g(x, u) with a known part g, or a subset of the
coordinates) never matches new transitions, so its results are recomputed, unless
`data_columns` says which columns of a transition its rows are (below).

| Model | Response | Recorded by |
|---|---|---|
| {class}`ddma.BoundedDerivativeModel` | *tightens* | `from_data`, `update`, `update_local` |
| {class}`ddma.MinimalSimulatingMap` | *tightens* | the data it keeps; `merge` gives the union |
| {class}`ddma.PartitionedSimulatingMap` | *tightens* | `from_data`, `update`, `intersect`, `intersect_` |
| {class}`ddma.GrowthMap` | *tightens* | `from_data`, `update`, `update_local` |
| growth-bound abstraction (Ajeleye et al. 2023) | *changes* | `build_growth_bound_abstraction` |
| scenario growth-bound abstraction (Kazemi et al. 2024) | *changes* | `build_scenario_abstraction` |

The two sampled abstractions fit a matrix to their draws per cell and input; more draws
can give a larger matrix, so they are recomputed after new data. A map built directly from
bounds, without data, records nothing, and its results are recomputed.

A model of part of each transition, such as one successor coordinate as a function of the
state and input ({class}`ddma.GrowthMap`), says which columns of the transition row (state,
input, successor, concatenated) its data are:

```python
g = GrowthMap.from_data(np.hstack([X, U]), Xn[:, 1], grid, J_lo, J_hi, w_lo, w_hi)
g.data_columns = (0, 1, 2, 4)  # x1, x2, u, x2' of a system with two states and one input
after_update(g.guarantee, all_data).state  # "holds" (r is the raw successor x2')
```

Other results attach a basis with {func}`ddma.core.with_data` and
{func}`ddma.core.data_basis` (with `columns=` for part of each transition).

## One update step

{func}`ddma.core.update_safety` takes a grid abstraction, its safety controller, the safe
cells, the data seen so far and the new transitions, and

1. updates the model, on a window of cells around each new point (ADHS 2024, eqs. (9)-(10);
   thesis Sec. 3.2) or everywhere;
2. recomputes the transitions of the cells whose model changed;
3. recomputes the controller from the old winning set when the verdict is *holds* or
   *unchanged* (the old set is checked once to be controlled invariant, then kept; if the
   check fails, the step recomputes from scratch and says why), and from scratch otherwise.
   A result whose chain records no data is recomputed: only a model that records its data
   says that more data only shrink it.

```python
from ddma.core import update_safety

res = update_safety(abstraction, controller, safe, data, new, window=2)
controller, data = res.controller, res.data  # res.verdict, res.grown, res.kept
```

The kept result is the same largest safe set as a synthesis from scratch on the updated
abstraction (tested), only cheaper. Tutorial 4 shows the loop on a pendulum.

For reach-avoid, {func}`ddma.core.update_reach_avoid` does steps 1 and 2 and then
recomputes the controller on the updated abstraction (the numbers of steps can change
everywhere, so there is no old set to keep fixed). When the verdict keeps the old result,
the old winning set must lie in the new one and no cell of it may need more steps than
before: for data consistent with the model's assumptions, a model that only shrinks gives
each pair a subset of its old successor cells and keeps every enabled pair enabled, so
every run of the updated abstraction under a controller is a run of the old one
[elementary]. Data that contradict the assumptions (a point outside the model's bounds)
can empty a box and disable a pair, so the step also checks that every pair enabled before
is still enabled. It reports any failed check as *to recompute*. {func}`ddma.core.update_controller` does the same for any solver
(Büchi, temporal-logic goals, ...), given as a function of the abstraction:

```python
from ddma import generalized_buchi
from ddma.core import update_controller, update_reach_avoid

res = update_reach_avoid(abstraction, controller, target, avoid, data, new, window=2)
res = update_controller(
    abstraction, controller, data, new, lambda a: generalized_buchi(a, targets, avoid), window=2
)
```

On the pendulum of the tests (30 x 30 cells, target $|x_1| \le 0.3$), 3,000 new
transitions grow the reach-avoid winning set from 259 to 410 cells.

## To revisit: growing the winning set while the bounds are re-estimated

Anas wants to tackle this (2026-12-16): new data also re-estimate the assumptions (the
derivative and disturbance bounds), which may grow, and the winning set should still grow
safely. With the rule above such results are recomputed. The room is left in the registry:
a response with `with_estimated=True`, registered with the sources that prove it, lifts the
estimated-assumption condition of {func}`ddma.core.after_update` for the results that carry
it. Open research question, saved on the project map; nothing of it is built.

## Not yet

- Confidence statements that hold for trajectory data or for data gathered along the
  closed loop: with the rule above, such results are recomputed from independent draws.
