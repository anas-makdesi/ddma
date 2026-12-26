# Promises with a probability, part by part (Lavaei et al. 2023; Kazemi et al. 2024)

**Source:** `lavaei2023compositional` (IEEE Open Journal of Control Systems 2, 2023, pp. 425-438; read as arXiv:2208.03485), Thm. 3.3 and Table 1;
`kazemi2024assume` (AAAI 2024, pp. 21223-21231; read as arXiv:2312.09938), eqs. (5), (6), Thm. 10 and the room example. Theory register [R-0241](../theory/R-0241.md).
**Code:** {mod}`ddma.methods.random_promise_control` ({func}`~ddma.methods.random_promise_control.control_random_part`), {func}`ddma.core.joint_probability`,
{func}`ddma.core.share_probability`, {func}`ddma.core.check_contracts`; reproductions `reproductions/ojcsys2023_lavaei.py`, `reproductions/aaai2024_kazemi.py`;
example `examples/rooms_with_promises.py`; tests `tests/test_random_promises.py`.

Contracts with a probability are explained in {doc}`../guides/composition`.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: planned (the harness has no measure yet for answers that are probabilities; that waits for the comparison phase).

## Problem

A hundred rooms in a ring, each with random disturbances. How likely is it that all stay comfortable for ten steps? A model of all rooms together is out of reach: with 11 cells per
room it has $11^{100}$ states.

## Idea

Look at one room. Its neighbours may do anything, as long as they stay comfortable, too. Compute the best controller against the worst neighbours, and the probability that it succeeds, for example 0.9992. Do this for each
room. If the disturbances of the rooms are independent, multiply: $0.9992^{100} \approx 0.92$.

Kazemi et al. add that the neighbours may be trusted to keep their *own* promise while this room keeps its promise, although each room then relies on the other. ddma does this for all promises of
[R-0239](../theory/R-0239.md) (boxes, timetables, deadlines), for any number of parts, and for disturbances that parts share.

## Assumptions

- Discrete time, a known noise law with exact probabilities of boxes (Gaussian or uniform, for example), and a last step $N$.
- Parts with bounds on one step (`nominal_box`), or parts with finitely many states.
- The noise is independent from step to step.
- Every controller sees the state of its own part and the time, with `knows="received"` also what arrived in earlier steps.

## Guarantee

A lower bound on the probability that all parts keep their promises for the whole run. Lavaei et al. learn the controller and check it afterwards by dynamic programming on the known model; Kazemi et al. report how often the learned controllers succeed in simulation. ddma computes the controller from the
noise law, and the grid error is already inside the number. Lavaei et al. subtract it at the end.

A small number does not mean that the network is bad: the grid may be coarse, or the promises too weak.

## Use

See the example in {doc}`../guides/composition`. `examples/rooms_with_promises.py` prints:

| cells per room | one room | 5 rooms | 100 rooms |
|---|---|---|---|
| 11 | 0.9764 | 0.8874 | 0.0918 |
| 41 | 0.9988 | 0.9941 | 0.8876 |
| 201 | 0.9992 | 0.9959 | 0.9207 |

The model of all five rooms together (`examples/five_rooms.py`) proves 0.9373 with 11 cells per room and 0.9975 with 15, in 10 and 47 seconds. On the same grid it is better, because it knows where the neighbours really are.
The promises allow finer grids and any number of rooms.

## Complexity

One small model per part and per set of received values that occurs in the assumption, and one backward pass of $N$ steps. The parts add up; their grids are never multiplied.

## Reproduction

**Lavaei et al., Table 1.**

| | one part | network, at least | simulated |
|---|---|---|---|
| 20 rooms, paper | 0.999943 | 0.902585 | 0.99888 |
| 20 rooms, eq. (6) with the paper's numbers | | 0.9026 | |
| 20 rooms, ddma (200 cells) | 0.999995 | 0.9999 | 1.000 (4000 runs) |
| 7 pieces of road, paper | 0.996837 | 0.932064 | 0.999999 |
| 7 pieces of road, eq. (6) with the paper's numbers | | 0.9321 | |
| 7 pieces of road, ddma (400 cells) | 0.997260 | 0.9810 | 0.998 (4000 runs) |

The arithmetic of the table is confirmed. The numbers for one part belong to the learned controllers of the paper, which are not printed, so they cannot be repeated exactly. ddma's bounds for the networks are higher, mostly because the
grid error is counted inside the backward pass and not once per part on top.

**Kazemi et al., the ring of 16 rooms.** Eq. (12) is printed without noise. The goal of each room is to stay in $[17, 23]$ for 40 steps and to be in $[21, 22]$ at some step.

- With this promise about the neighbours, a room keeps it for sure only if it starts in $[21, 22]$ already. The neighbours may stay at 17 degrees until step 39, and then a room with full heating gets no further than 19.16 degrees. So the
  worst case that Thm. 10 needs is 0 from all other starts, while Fig. 6 of the paper shows simulated success near 1.
- With a timetable instead ("so many degrees after so many steps") all 16 rooms are proven to be in $[21, 22]$ from step 31 on, from every start in $[17, 23]$.

This is not an error of the paper, which reports simulated frequencies there. It shows that the choice of the promise decides what can be proven.

**Not reproduced:** the learning curves, the traffic lights and the grid world of Kazemi et al.; the controllers and Fig. 2 of Lavaei et al. See {doc}`the reproduction page </guides/reproduction>`.

## Pitfalls

- *The coin that comes back.* A number measured with recorded signals is not enough, see {doc}`../guides/composition`. ddma asks for a proof against signals that react.
- *Shared noise.* The product is too large then. Give the joint law with `noise=`.
- Thm. 11 of Kazemi et al. (goals without a time limit) is not used in ddma.
