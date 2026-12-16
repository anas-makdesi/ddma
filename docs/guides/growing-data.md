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
| **tightens** | more transitions can only shrink the model, so a result proven with the old model still holds with the new one, and can only improve | the worst-case models from given bounds: their bounds on a cell are a minimum (upper bound) and a maximum (lower bound) over the data points (Makdesi, Girard and Fribourg 2024, ADHS, eqs. (7)-(10); TAC 2024, Thm. 1) |
| **changes** | the result must be recomputed once its data change | bounds or confidence levels estimated from the data (TAC 2024, Sec. IV) |

Why the first row keeps old results: if every successor box of the new model lies in the
corresponding box of the old one, a set that one input per cell keeps inside under the old
model is still kept inside under the new one [elementary]. So the old safe set stays safe
and the new largest safe set contains it; Algorithm 1 of the ADHS 2024 paper uses this to
add cells only.

Why the second row does not: for instance, on $y = \sin(3z)$ with noise in
$[-0.05, 0.05]$, the disturbance bound estimated by the TAC method is 0.46 with 200 data
points and 0.60 with 4,000. The bound grew, so the model grew, and a safe set certified with
the smaller model is not covered by the larger one. A confidence level $1 - \beta$ is also a
statement about one draw of independent data; data recorded along the closed loop, where
each input depends on earlier data, are not independent draws.

The rule {func}`ddma.core.after_update` applies (decided with Anas on 2026-12-16: keep and
grow where proven) walks the chain of guarantees of a result and
gives:

- **unchanged** when the new data hold exactly the transitions the result used;
- **holds** when every guarantee of the chain that rests on data has response *tightens*, all
  its transitions are still in the new data, and no assumption of the chain was estimated
  from data;
- **to recompute** otherwise, with one reason per guarantee. A recomputation that needs
  independent draws must use data that are independent draws ({doc}`data`).

```python
from ddma.core import after_update

v = after_update(controller.guarantee, all_data)   # all_data = old.extend(new)
v.state, v.reasons
```

{class}`ddma.BoundedDerivativeModel` records the transitions it has learnt
(`model.data_basis`, response *tightens*), and its guarantee carries them, so the guarantee
of every controller built on it does too. Other results attach a basis with
{func}`ddma.core.with_data` and {func}`ddma.core.data_basis`.

## One update step

{func}`ddma.core.update_safety` takes a grid abstraction, its safety controller, the safe
cells, the data seen so far and the new transitions, and

1. updates the model, on a window of cells around each new point (ADHS 2024, eqs. (9)-(10);
   thesis Sec. 3.2) or everywhere;
2. recomputes the transitions of the cells whose model changed;
3. recomputes the controller, keeping the old winning set without re-testing it when the
   verdict is *holds* or *unchanged*, and from scratch otherwise.

```python
from ddma.core import update_safety

res = update_safety(abstraction, controller, safe, data, new, window=2)
controller, data = res.controller, res.data      # res.verdict, res.grown, res.kept
```

The kept result is the same largest safe set as a synthesis from scratch on the updated
abstraction (tested), only cheaper. Tutorial 4 shows the loop on a pendulum.

## Not yet

- Confidence statements that hold for trajectory data or for data gathered along the
  closed loop: with the rule above, such results are recomputed from independent draws.
- The other models (minimal and partitioned simulating maps, growth maps, the scenario
  growth bounds) do not record their data yet; attach a basis by hand.
- Reach-avoid and the other solvers have no update step of their own yet (recompute them).
- The compatible single-valued estimate and the MPC scheme of the ADHS 2024 paper.
