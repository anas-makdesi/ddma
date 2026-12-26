# Timed automata with zones (Behrmann, Bouyer, Larsen, Pelánek 2006)

**Source:** `behrmann2006lower` ("Lower and upper bounds in zone-based abstractions of timed automata", Int. J. Software Tools for Technology Transfer 8(3), 2006, pp. 204-215), read in full on 2026-12-25 in the authors' version (open text on an author's page).
Theory register: [R-0220](../theory/R-0220.md). **Code:** {mod}`ddma.methods.clock_zones`; reproduction `reproductions/sttt2006_behrmann.py`; tests `tests/test_clock_zones.py`. Methods catalogue #44, wave 14, roadmap M2.66.

## Status

- MATLAB: planned (full parity, later stage); needs no outside tool.
- Comparison: not comparable because the method checks a given system and computes no controller.

## What it does

It answers one question about a system with clocks (a [timed automaton](alur1994theory.md)): can it ever get to a given, say unsafe, location? The answer is exact, as with clock regions, but far fewer sets of clock readings are looked at. Two ideas:

- *Zones.* All readings that are possible at a location are kept as one set, given by bounds on the clocks and on their differences.
- *Two numbers per clock.* If a clock is only ever tested by "at least 10" and "at most 1,000,000", then above 10 a smaller reading is always as good as a larger one. So all larger readings can be put together, and the million no longer matters.

```python
from ddma.methods.clock_zones import ZoneGraph, reach
from ddma.methods.timed_automata import TimedAutomaton, TimedEdge as Edge

# a tick every minute; an alarm after 10 minutes, a normal end before a million
clock = TimedAutomaton(
    ("on", "alarm", "end"), "on", ("x", "y"),
    (Edge("on", "on", "tick", "y = 1", "y"), Edge("on", "alarm", "ring", "x >= 10"),
     Edge("on", "end", "stop", "x <= 1000000")),
    strict=False,
)  # fmt: skip
print(ZoneGraph(clock).n_states)  # 14 zones, whatever the last number is
found = reach(clock, "alarm")
print(found.reachable, found.run)  # True ring@10
```

{func}`~ddma.methods.clock_zones.reach` returns a run with exact times when the location can be reached, and a guarantee when it cannot. {func}`~ddma.methods.clock_zones.with_invariants` adds the source's invariants ("stay here at most 5 minutes") to an automaton.

Sizes and times on one core, states of the zone graph against states of the region automaton (the locations found are the same):

| System | zones | regions |
|---|---|---|
| railroad crossing of Alur and Dill | 16 | 233 |
| Fischer's protocol, 2 / 3 / 4 processes | 18 / 65 / 220 | 65 / 972 / 16,315 (2.5 s; zones 0.04 s) |
| Fig. 1 with 100 in place of $10^6$ | 14 | 1,058 |

## Which of the two to use

{mod}`ddma.methods.clock_zones` for "can this location be reached" (safety). {mod}`ddma.methods.timed_automata` for endless runs: is there a run in which time grows for ever, does every run meet a timed specification. A location that is reached only by runs that then get stuck counts as reachable here.

{meth}`~ddma.methods.clock_zones.ZoneGraph.as_abstraction` gives the zone graph as an abstraction of the timed automaton with the relation kind `time_abstract_simulation`, one way: what holds for every order of events in the graph holds for the automaton.

## Reproduction (`reproductions/sttt2006_behrmann.py`)

| Result | Source | ddma |
|---|---|---|
| Fig. 1, zones at the first location | one number per clock: $x - y = k$ for $0 \le k \le 10^6$ and $x - y > 10^6$; two numbers: $0 \le k \le 10$ and $x - y > 10$ | 102 and 1002 for the constants 100 and 1000 (constant + 2); 12 for 100, 1000 and $10^6$ |
| Fig. 2, one clock, four cases | larger in three, equal in one | equal |
| Fig. 3, order of the operators, Prop. 2 | all arrows; two operators cannot be compared; the set allowed by Prop. 2 need not be convex | all hold on 150 random zones; examples found |
| Sec. 5, Lemmas 5 to 7 | the operations on smaller matrices give the same bounds | equal after two corrections, see below |
| Fig. 6, two jobs on two machines | "minimal time", not printed; $n + 1$ numbers per zone | 9; 3 numbers for 2 jobs |
| Table 2, Fischer's protocol and CSMA/CD | states with one number per clock / per location / two numbers | same order and growing gain, other counts: see below |

Table 2 cannot be compared number by number: the source does not print its models. With the models that the TChecker project uses for the same two protocols, ddma has (source in brackets):

| Model | -n1 | -n2 | -n3 |
|---|---|---|---|
| Fischer 5 | 46,361 (82,685) | 1,791 (16,980) | 727 (2,870) |
| Fischer 6 | more than 60,000 (1,489,230) | 10,719 (158,220) | 2,378 (11,484) |
| CSMA/CD 5 | 5,139 (27,174) | 2,132 (10,569) | 267 (2,027) |
| CSMA/CD 6 | 43,876 (287,109) | 14,506 (87,977) | 712 (6,296) |

One-time check on 2026-12-26 with the [model files on UPPAAL's benchmark page](https://www.it.uu.se/research/group/darts/uppaal/benchmarks/) (generated in 2001; the source took other examples from UPPAAL's website and does not say which files of these two protocols it used). The numbers per location were set for each process by itself, without the value of the shared variable: Fischer with 5 processes 30,081 / 12,001 / 977 zones, CSMA/CD with 5 stations 5,574 / 2,227 / 664. The order stays the same, the counts of the source are still larger, and other ways to count (without inclusion, zones before the wait) do not give them either. Why is not known.

From 5 to 6 processes the last column grows by 3.3 for Fischer and 2.7 for CSMA/CD in ddma, by 4.0 and 3.1 in the source; -n2 grows by 6.0 and 6.8 against 9.3 and 8.3. The three industrial models, times, memory and the convex hull column are not reproduced.

## Remarks on the source

- **Fig. 5, LU-Tighten**, the update of the smaller matrices of Sec. 5, needs two corrections: its two conditions stand in each other's place, so as printed a guard on a clock with only one sort of comparison is forgotten, and one step is missing for the normal form ([R-0220](../theory/R-0220.md)). Example: clock $x = 0$, guard $x \ge 3$; as printed one can pass. ddma does not use these matrices, and
  the source says its tool did not either. The theorems are not touched. The journal's print was not compared.
- The matrices of Sec. 4 forget that clocks are not negative when a clock has no comparison from above. ddma puts it back; nothing else changes.

## Limits

- Reachability only, no endless runs (above), no controller.
- Guards compare one clock with one number. With differences of clocks in guards the operators are wrong, as the source says (Sec. 1, related work).
- Written in Python: about a second for 2,000 states. UPPAAL and TChecker are much faster on large models. A still larger set than the zone can be used in the test "nothing new here" (`herbreteau2016better`); not built.
