# Several players: can the others keep their promises?

You want to merge into a lane. The other car promises to open its gap, and you may rely on that. This page shows how to ask ddma for a controller that uses the promise, and how to make sure that it does not "win" by blocking the other car. The mathematics is [R-0355](../theory/R-0355.md).

## The trap

The gap is 5.1 m and counts as open from 6 m. The other car can add up to 1.4 m per step, and you can squeeze the gap by driving into it.

- If you may squeeze by 2 m per step, the gap goes to 5.1 + 1.4 − 2 = 4.5 m and keeps shrinking. The other car can't open it. "If the gap opens, I merge" is then true, although you never merge.
- If you may squeeze by at most 1 m, the gap is at least 5.5, then 5.9, then 6.3 m. It opens, whatever you do.

So ddma answers two questions: do I reach my goal if the promise is kept, and **can the other car always keep it, whatever I do?** For the second one it solves again with the roles swapped: the other car steers, and everything you may do is a disturbance.

## Who decides what

{class}`~ddma.core.Players` says which player decides which input, and what each may do at most. The state is the gap $g$ and your sideways position $y$; the lane starts at $y = 3$.

```python
import numpy as np
from ddma.core import Box, DiscreteTimeSystem, Players, read_hoa
from ddma.methods.symbolic import build_box_abstraction
from ddma.synthesis.players import win_with_promises


def step(x, u, w=None):  # u: my push on the gap, my steering, the other car's push
    gap = np.clip(x[..., 0] + u[..., 0] + u[..., 2], 0, 10)
    side = np.clip(u[..., 1], x[..., 1] - 0.7, x[..., 1] + 0.7)
    return np.stack([gap, side], -1)


X = Box([0, 0], [10, 4])
road = DiscreteTimeSystem(step, X, Box([-2, 0, -1.4], [0, 4, 1.4]))
cars = Players(road, {"me": [0, 1], "other": [2]}, {"me": Box([-1, 0], [0, 4])})
```

Here the limit "squeeze by at most 1 m" is a promise of *yours*. Everything below holds as long as all players stay within their limits.

`cars.view("me")` is the system as you see it, `cars.view("other")` as the other car sees it. Each view gets its own grid. This step grows with every argument, so its corners bound it:

```python
def image(x_lo, x_hi, u_lo, u_hi):  # a box with all next states
    return step(x_lo, u_lo), step(x_hi, u_hi)


def grid(player, inputs):
    return build_box_abstraction(
        cars.box_image(player, image),
        X,
        inputs,
        (50, 80),
        assume_invariant=True,
        system=cars.view(player),
    )


mine = grid("me", [[a, t] for a in (-1, 0) for t in (0.025, 1.325, 3.975)])
theirs = grid("other", [[-1.4], [0.0], [1.4]])
```

A {class}`~ddma.core.LinearSystem`, or a model learned from data, has such a function already; then `cars.box_image(player)` is enough.

## Goals and promises

They are deterministic automata, for example from a translator such as Spot. The promise is "the gap opens at some time, and then stays open". My goal is to merge, and I owe "no crash before that" in any case, also when the promise is broken.

```python
def automaton(names, states, acceptance, body):
    return read_hoa(
        f"HOA: v1\nStates: {states}\nStart: 0\nAcceptance: {acceptance}\nAP: {names}\n"
        f"properties: trans-labels explicit-labels trans-acc deterministic\n--BODY--\n{body}--END--\n"
    )


stays_open = automaton(
    '1 "open"', 2, "1 Inf(0)", "State: 0\n[0] 1 {0}\n[!0] 0\nState: 1\n[0] 1 {0}\n"
)
merge = automaton('1 "merged"', 2, "1 Inf(0)", "State: 0\n[0] 1 {0}\n[!0] 0\nState: 1\n[t] 1 {0}\n")
no_crash = automaton(
    '2 "crash" "merged"', 2, "0 t", "State: 0\n[1] 1\n[!1 & !0] 0\nState: 1\n[t] 1\n"
)
sets = {
    "open": Box([6, 0], [10, 4]),
    "crash": Box([0, 1.5], [4, 3]),  # between the lanes while the gap is small
    "merged": Box([0, 3], [10, 4]),
}

answer = win_with_promises(
    cars, "me", mine, merge, {"other": (theirs, stays_open)}, sets, always=no_crash
)
on_ramp = mine.X.cell_boxes(np.arange(mine.X.n_cells))[1][:, 1] <= 1.5
print(answer.in_words(on_ramp))
```

It says that you reach the goal from 98.6 % of the starts on the ramp if the promise is kept, and that the other car can keep it from all of them. `answer.contains(x)` tells for a state `x` whether both are proven, and `answer.guarantee` is the guarantee for the real cars. `answer.can_always_keep("other")` is True here: at every moment of every run the other car can still keep its promise, unless it is broken already. So if it could be kept at the start and gets broken, it was not you.

## The three answers

With a limit of 2 m and the promise "open again and again", the first number is 98.6 % too, but:

| | limit 1 m, "opens, then stays open" | limit 2 m, "open again and again" |
|---|---|---|
| I reach my goal if the promise is kept | 98.6 % | 98.6 % |
| the other car **can keep** the promise (`keepable_cells`) | all starts | none |
| under my controller the promise **can't be kept** (`blocked_cells`) | none of these | 98.6 % |
| ... and I never merge, whatever the other does (`hollow_cells`) | none | 64.9 % |

- *Can keep* is proven for the real system.
- *Can't be kept under my controller* is proven too, but only for the controller that ddma found. Another one may leave the other car more room. It does not say who is to blame either: from some starts a promise can be hopeless whatever you do.
- *Never merges* (`hollow_cells`) also catches promises that can each be kept alone, but not all together.
- Everything else is **not proven**, and that is **not** "can be blocked". With a limit of 1.2 m the gap can still grow by 1.4 − 1.2 = 0.2 m per step, so the other car can always open it. This grid proves it from only 40 % of its cells, because 0.2 m is one cell.

What to do when a promise can't be proven: use a finer grid for the other car (the grids may differ), a stricter limit for yourself, or a weaker promise.

For a goal about several players together, such as "never both in the crossing", see {doc}`joint-goals`.

## Limits

- Every player measures the whole state exactly, and time runs in steps. Sample a continuous-time system first.
- Promises are about states, not about inputs. For a plan, an announcement about inputs ("I open the gap by at least 1 m in each of the next three steps") can be used: see [planning](planning.md), section "Another model at each step".
- The check is strict: it asks that the promise can be kept against *everything* you may do within your limits, not only against the controller you use. A controller that squeezes once and then stops is not recognised as harmless.
- More than two players work the same way: every promise is checked against all others together.
- Python only.
