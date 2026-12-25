# Timed automata (Alur and Dill 1994)

**Source:** `alur1994theory` (Alur and Dill, "A theory of timed automata", Theoretical Computer Science 126(2), 1994, pp. 183-235), read in full on 2026-12-25 (open text on the first author's page).
Theory register: [R-0184](../theory/R-0184.md). **Code:** {mod}`ddma.methods.timed_automata`, {mod}`ddma.synthesis.emptiness`; reproduction `reproductions/tcs1994_alur.py`; tests `tests/test_timed_automata.py`. Methods catalogue #43, wave 14, roadmap M2.64.

## Status

- MATLAB: planned (full parity, later stage); needs no outside tool.
- Comparison: not comparable because the method checks a given system and computes no controller.

## What it does

A timed automaton is a finite automaton with clocks: "the gate closes less than one minute after the signal". Time is continuous, so there are infinitely many states. The method shows that only finitely many differences between clock readings matter, builds the finite automaton of these *regions*, and answers on it, without error:

- can the system do anything at all, for ever ({meth}`~ddma.methods.timed_automata.TimedAutomaton.is_empty`)?
- does every run meet a requirement that is given as a deterministic timed automaton ({func}`~ddma.methods.timed_automata.check`)? If not, a run that breaks it is returned, with times.

```python
from ddma.methods.timed_automata import TimedAutomaton, TimedEdge as Edge, check, parallel

# a heater switches off exactly 2 minutes after it was switched on
heater = TimedAutomaton(
    ("off", "on"), "off", "x",
    (Edge("off", "on", "start", None, "x"), Edge("on", "off", "stop", "x = 2")),
)  # fmt: skip


def person(guard=None):  # presses start after each stop
    return TimedAutomaton(
        ("wait", "press"), "press", "y",
        (Edge("press", "wait", "start", guard), Edge("wait", "press", "stop", None, "y")),
    )  # fmt: skip


def at_most(bound):  # from one start to the next
    return TimedAutomaton(
        ("before", "after"), "before", "z",
        (Edge("before", "after", "start", None, "z"),
         Edge("after", "after", "start", f"z <= {bound}", "z")),
    )  # fmt: skip


print(check(parallel([heater, person("y < 1")]), at_most(3)).holds)  # True
found = check(parallel([heater, person()]), at_most(3))
print(found.holds)  # False: nobody tells the person to hurry
print(found.counterexample.word[:3])  # the third event, a start, comes too late
```

All clocks start at 0, so `y < 1` also limits the first `start`. Guards are text: comparisons of one clock with a number, joined by `and`, `or`, `not`. Numbers are read exactly. An edge may read several events at once, and a specification may use formulas over events, as in Sec. 7 of the source.

## Where it sits in ddma

{meth}`~ddma.methods.timed_automata.TimedAutomaton.hybrid` gives the automaton as a hybrid system of the core ({doc}`../guides/hybrid`): one mode per location, clocks as states with rate 1, resets, jumps made by the surroundings, and steps that end with an event. {meth}`~ddma.methods.timed_automata.RegionAutomaton.as_abstraction`
gives the finite model as an abstraction with the relation kind `time_abstract_simulation`: it speaks about the order of events, not about their times. The finite model carries progress facts about the clocks, "no run stays for ever where the clock is between 0 and its largest constant", because an endless run of the finite model may belong to
infinitely many events in finite time.

## Reproduction (`reproductions/tcs1994_alur.py`)

| Example | Source | ddma |
|---|---|---|
| 3.9 (Fig. 4), clock values along a run | [0, 0], [0, 2], [0.7, 0], [0.8, 0.1], [3, 2.3] | equal |
| 3.16 (Fig. 7), sample word with shrinking delays | accepted | its first six letters are possible |
| 4.4 (Fig. 9), regions for $c_x = 2$, $c_y = 1$ | 6 corner points, 14 open line segments, 8 open regions | equal; the bound of Lemma 4.5 is 192 |
| 4.7, time successors of $1 < x < 2$, $0 < y < x - 1$ | itself and four more | equal |
| 4.9 (Fig. 10), region automaton | 9 states, 19 edges (counted in the figure); the edge from $s_2$ to $s_3$ is never taken | equal |
| 4.12 and 4.15 | time grows only in $s_3$ with $x > 1$, $y > 1$; orders of events $ac(ac)^* d^\omega$ | equal |
| 6.2 (Figs. 5 and 14) | the deterministic automaton accepts the same words | Fig. 14 is deterministic and accepts every word of Fig. 5; the other direction has no algorithm in general |
| 7.3 to 7.7, two channels | only with the times is the order always $a, b, c$ | equal; without them ddma returns the run $a, b, a, c, \dots$ |
| 7.5, railroad crossing | the gate is closed while the train is inside; it is never closed for 10 minutes; the first fails without the times | both hold, the first fails without the times; see the remarks |

For the crossing the finite automaton of the system has 233 states and 4682 edges. New numbers, not in the source: the gate opens less than 7 minutes after it has closed, and 6.5 is too short. From 106 of the 233 states no run goes on in which all three parts take part for ever, for example when the train is still inside at 5 minutes and can no longer leave in time; from 20 of them nothing
can go on at all. Such runs are not runs of the system, so the check says nothing about them; {meth}`~ddma.methods.timed_automata.RegionAutomaton.live` lists these states.

Not reproduced: the undecidability results of Sec. 5 and the tables of language classes (Figs. 15, 16) are theorems, not computations.

## Remarks on the source

- **Fig. 20 (safety) must be read on the events *in*, *out*, *up*, *down* only.** Its last state, "train inside", has no loop. Read with the labels as explained in the text ("any event set not containing ..."), an event that has nothing to do with it, such as the gate idling, is then a violation, and the claim is false: approach, lower, down, in, idle. The text says that the specification refers to the four
  events only, and with this reading the claim holds. ddma waits on events that a specification does not list.
- **Fig. 21 (closing time) is not deterministic as drawn.** The loop at $s_1$ has no event label, so *up* can also be read there, while the text calls the automaton deterministic. With "not *up*" at the loop it is, and the claim holds.
- **Equal times.** The remark after Def. 3.1, that everything also holds when events may have equal times, needs one more condition in Def. 4.11 (R-0184, item 5). ddma has it, with `strict=False`, where also the first event may happen at time 0.

None of this touches the theorems for the model of the source.

## Limits

- The number of regions grows exponentially with the number of clocks and with the size of the constants. Tools such as UPPAAL work on *zones* (unions of regions) instead, which ddma does not have; Behrmann et al. 2006 is only noted in the project's method list.
- Clocks are compared with numbers, not with each other. Sums of clocks make the question undecidable (Thm. 5.9).
- Several properties are checked one by one: a specification put together with `parallel` also asks that each of its parts sees infinitely many events.
- The specification must be deterministic; otherwise the question is undecidable (Thm. 5.2).
- No controller is computed. A clock that runs at another rate, a price or an input is outside this model.
