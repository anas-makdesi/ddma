# One goal about several players

Two cars come to a crossing, and they must never be in it together. Each car has its own controller, so each can only promise something about itself. This page shows how to ask ddma whether the promises together are enough, and how to get the proof for the real cars. The mathematics is [R-0379](../theory/R-0379.md).

## The example by hand

The crossing lies between 10 and 14 m. In one step a car drives up to 3 m, and it ends at most 0.05 m away from where it wanted to be.

- Car A starts at 4 m and promises: **from step 6 on I am past 14 m.** With 2 m per step it is at $4 + 6 \cdot 2 = 16$ m, or at least $16 - 6 \cdot 0.05 = 15.7$ m.
- Car B starts at 0 m and promises: **until step 5 I am in front of 10 m.** With 1.8 m per step it is at $5 \cdot 1.8 = 9$ m, or at most 9.25 m.

Up to step 5 only A can be in the crossing, and from step 6 on only B. So never both. ddma draws this last conclusion itself.

## The promises alone

```python
import numpy as np
from ddma.core import Box, Contract, LinearSystem, Promise, interconnect, read_hoa
from ddma.methods.promise_control import control_part
from ddma.synthesis.joint_goals import check_joint_goal, prove_joint_goal

road, crossing = Box([-1], [40]), Box([10], [14])
past, before = Box([14.01], [40]), Box([-1], [9.99])

promises = {
    "A": Promise.timetable([road] * 6, then=past),  # steps 0 to 5 anywhere, then past it
    "B": Promise.timetable([before] * 6, then=road),  # steps 0 to 5 in front of it
}
sets = {"a_inside": {"A": crossing}, "b_inside": {"B": crossing}}
never_both = "!(a_inside & b_inside)"
check_joint_goal(promises, never_both, sets).implied  # True
```

If A only promises to be past the crossing from step 7 on, the promises are too weak. ddma then shows a history that keeps every promise and still ends with both cars inside, here at step 6:

```python
late = promises | {"A": Promise.timetable([road] * 7, then=past)}
weak = check_joint_goal(late, never_both, sets)
print(weak.in_words())
```

This does not mean that the cars will do this. It means that nothing they promised rules it out.

## The proof for the real cars

{func}`~ddma.methods.promise_control.control_part` finds a controller for each car alone. {func}`~ddma.synthesis.joint_goals.prove_joint_goal` proves that each car keeps its promise and that the goal follows.

```python
def drive(start, promise):
    error = Box([-0.05], [0.05])
    car = LinearSystem(
        [[1.0]], [[1.0]], E=[[1.0]], state_space=road, input_space=Box([-0.1], [3]),
        disturbance=error, initial=Box([start], [start]),
    )  # fmt: skip
    contract = Contract(promise, disturbances=error)
    speeds = [[-0.1], [0], [1], [1.8], [2], [3]]  # -0.1: back up a little to hold the place
    return control_part(car, contract, 410, speeds).closed_loop(), contract


def cars(promises):
    a, b = drive(4, promises["A"]), drive(0, promises["B"])
    return interconnect([a[0], b[0]], names=["A", "B"], contracts=[a[1], b[1]])


answer = prove_joint_goal(cars(promises), never_both, sets)
answer.proven  # True, with answer.guarantee
```

The cars here do not influence each other. When the parts do, each contract says what a part assumes about the others, and {func}`~ddma.core.check_contracts` checks that this fits together ({doc}`composition`). The joint goal is then proven in the same way.

## Between two steps

The proof above speaks about the steps, not about the time between them. At step 5, A may still be at 13 m and B at 9.9 m. One step later both promises are kept if A is at 15 m and B at 12 m, but on the way both were inside.

A stronger goal repairs this: *in every step, B is in front of the crossing at both ends of the step, or A is past it at both ends.* If a car moves in one direction within a step, it then stays in front, or past, for the whole step. So the cars are never both inside, also not on the way. This goal needs a memory of one step, so it is an automaton:

```python
one_stays_out = read_hoa("""HOA: v1
States: 3
Start: 0
Acceptance: 0 t
AP: 2 "a_past" "b_before"
properties: trans-labels explicit-labels trans-acc deterministic
--BODY--
State: 0 "start, or both hold"
[0 & 1] 0
[0 & !1] 1
[!0 & 1] 2
State: 1 "only A is past it"
[0 & 1] 0
[0 & !1] 1
State: 2 "only B is in front of it"
[0 & 1] 0
[!0 & 1] 2
--END--""")
places = {"a_past": {"A": past}, "b_before": {"B": before}}
check_joint_goal(promises, one_stays_out, places).broken_at  # 6: the promises are too weak

earlier = promises | {"A": Promise.timetable([road] * 5, then=past)}  # past it from step 5 on
between = prove_joint_goal(cars(earlier), one_stays_out, places)
between.proven  # True
```

## Which goals

| goal | how to write it |
|---|---|
| something holds at every step | a formula: `"!(a & b)"` |
| something with an order, a memory or a deadline | a deterministic automaton |
| "both are through some day", "again and again" | an automaton with such an acceptance condition; it follows, for example, from a deadline in the promises |
| the distance between two parts | a {class}`~ddma.core.Polytope` over the signals side by side: $x_A - x_B \ge 2$ is `Polytope([[-1, 1]], [-2])` |

A promise itself may not say "some day" (see {doc}`composition`), but a joint goal may, because it is a conclusion and nobody relies on it.

## Limits

- *Not implied* means that the promises are too weak, not that the goal fails. Strengthen a promise: the history shows where.
- For goals about boxes the answer is yes or no. With polytopes the check can end with "not decided". Borders are compared exactly, without a tolerance.
- The proof that a car keeps its promise has a tolerance of $10^{-12}$ at every step. This matters only for a promise that is kept without any room to spare.
- Discrete time only, and every promise is about the part's own signal.
- The number of cases grows with the number of parts that one goal names. "At most one of eight cars" is fine. For many more, prove the goal pair by pair. An automaton can name at most 16 sets, a formula any number.
- With random parts the goal gets the probability that all promises are kept ({func}`~ddma.core.check_contracts`).
- ddma does not look for the promises here. {func}`~ddma.methods.promise_search.find_promises` does that for goals of single parts.
- For players that share one system, such as a gap that both push, see {doc}`players`. A joint goal for those is not built yet.
- Python only.
