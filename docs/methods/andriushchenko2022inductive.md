# A robot that cannot see where it is (Andriushchenko, Češka, Junges, Katoen 2022)

**Source:** `andriushchenko2022inductive` (UAI 2022, read as arXiv:2203.10803), Table 2, rows "Grid-av". The search in ddma is another one: policy iteration on tables, `hansen1998solving` (UAI 1998, read as arXiv:1301.7380), Fig. 2.
**Code:** {mod}`ddma.synthesis.noisy_readings` ({func}`~ddma.synthesis.noisy_readings.reach_avoid_plan` with `horizon=None`);
reproduction `reproductions/uai2022_andriushchenko.py`; tests `tests/test_noisy_readings.py`.

How to use it is explained in {doc}`../guides/noisy-readings`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because the shared tasks give the controller the exact state.

## Problem

A robot stands in one of 14 cells of a 4 × 4 grid, each equally likely. The two other cells are the goal, in a corner, and a bad cell; both end the run. The robot moves right, left, up or down, and learns only whether the run has ended. In the second version a move fails with probability 0.1. There is no time limit. How often can it reach the goal?

## Idea

The controller is a table: each line has an input, and for each reading the next line. The lines may name each other in circles. The paper searches through all tables of a given size and drops many at once with the help of a checker. Hansen's method, which ddma uses, starts from a simple table and improves it: it computes what each line achieves, forms new lines in front of the present ones, and replaces lines that are beaten.

## Guarantee

The number is proven for the table that is returned (`R-0282`), whatever the search did. ddma does not claim that no other table is better.

## Reproduction

| | published | ddma | lines |
|---|---|---|---|
| always move right | 0.21 (PRISM) | 0.2143 = 3/14 | 1 |
| no failing moves | 0.93 (Storm and the paper) | 0.9286 = 13/14 | 4 to 6 |
| a move fails with 0.1 | 0.85 (Storm), 0.92 (the paper, 874 s; 0.93 by going through all tables of one size) | 0.9285 to 0.9286 | 12 to 17 |

For the last row `ho2024sound` (Table 2) prints 0.928 as lower and as upper bound of the best value; $13/14 = 0.92857$.

**The place of the bad cell is not printed.** ddma tried all places. The published number comes out exactly when the bad cell is one of the four inner cells; for every other place there is a plan that always succeeds.

## Known issues

- Not reproduced: the other rows of the table, whose models are not printed, and all computation times. Hansen's own examples have discounted costs and are not covered.
- `winterer2020strengthening`, Fig. 6, draws the bad cell next to the goal. With that place the published 0.93 is not the best value, 1 is.
