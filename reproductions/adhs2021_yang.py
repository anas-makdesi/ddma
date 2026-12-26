"""Yang and Ozay, ADHS 2021: Safety control synthesis for systems with missing measurements
(theory register R-0266; ddma.methods.late_readings.LostReadings).

Example 3 of the source: a car drives towards a crossing while a pedestrian walks. The state is
(c, v, p): the car's position, its speed and the pedestrian's position, all integers; the input
u in {-1, 0, 1} changes the speed; the pedestrian moves by w in {0, 1}, unknown to the car. The
pedestrian's position is read exactly, but of any 4 readings in a row up to 2 may be missing
("(4, 2)-firm"). The car always knows its own position and speed. The script drops the whole
reading, which is the same here: the car's motion has no unknown part and does not depend on
the pedestrian, so its position and speed stay known.

Reported: the winning set with missing readings is the winning set with every reading; the car
is then more careful; never reading again after the start is safe too but never lets the car
cross.

What the source does not print (chosen here): the largest position, speed and pedestrian
position (47, 8 and 11). The source was read through an automatic web reader, not in the
original PDF. The unsafe set (18) and the pedestrian's rule (19) are taken from that reading:
unsafe is c = c* with p = p*, and c < c* < c + v with p = p* - 1 (the car passes the crossing
while the pedestrian may step onto it); the pedestrian does not wait on the crossing or next to
it when the car stands on it, and stays at the last position.

Example 4 (a linear system, (7, 4)-firm) is not reproduced: its safe set is not printed.

Run:  python reproductions/adhs2021_yang.py
"""

import numpy as np

import ddma
from ddma.core import ExplicitTransitions, ReadingLosses
from ddma.methods.late_readings import LostReadings

C, V, P = 47, 8, 11  # largest position, speed, pedestrian position (not printed)
C_STAR, P_STAR = 39, 9
START = (5, 7, 4)
INPUTS = (-1, 0, 1)


def number(c, v, p):
    """State number of (c, v, p), c and p from 1, v from 0."""
    return ((c - 1) * (V + 1) + v) * P + p - 1


def model():
    """The finite system and the mask of its safe states."""
    c, v, p = (g.ravel() for g in np.indices((C, V + 1, P)))
    c, p = c + 1, p + 1
    unsafe = (c == C_STAR) & (p == P_STAR)
    unsafe |= (c < C_STAR) & (c + v > C_STAR) & (p == P_STAR - 1)
    waits = (p == P) | ~((c == C_STAR) & (v == 0) & ((p == P_STAR) | (p == P_STAR - 1)))
    walks = p < P
    rows = []
    for i in range(c.size):
        for u in INPUTS:
            nxt = min(c[i] + v[i], C), min(max(v[i] + u, 0), V)
            rows.append([number(*nxt, p[i] + w) for w, ok in ((0, waits[i]), (1, walks[i])) if ok])
    ptr = np.concatenate([[0], np.cumsum([len(r) for r in rows])])
    enabled = np.ones((c.size, len(INPUTS)), bool)
    return ExplicitTransitions(enabled, ptr, np.concatenate(rows)), ~unsafe


def crossing_time(T, L, ctrl, losses, steps=60):
    """Periods until the car is past the crossing from the source's start (c, v, p) = (5, 7, 4)
    when the pedestrian first waits one period and then walks (the source's w = 0 1 1 1 ...),
    ``losses`` gives the readings (1: missing), and the car takes the largest allowed input."""
    x = number(*START)
    s = x if L is None else int(L.single[x])
    for k in range(steps):
        if x // ((V + 1) * P) + 1 > C_STAR:
            return k
        u = int(ctrl.allowed_inputs(s)[-1])
        nxt = sorted(int(z) for z in T.successors(x, u))
        x = nxt[0] if k == 0 else nxt[-1]
        s = x if L is None else L.after(s, u, None if losses[k % len(losses)] else x)
    return None


def solve(T, safe, losses):
    """``(model, controller, winning mask over the states read first)``."""
    if losses is None:
        ctrl = ddma.safety(T, safe)
        return None, ctrl, ctrl.domain
    L = LostReadings(T, losses)
    ctrl = ddma.safety(L, L.lift(safe))
    return L, ctrl, ctrl.domain[L.single]


def main():
    print("Yang and Ozay 2021, Example 3: car and pedestrian, up to 2 of any 4 readings missing")
    T, safe = model()
    _, full, win = solve(T, safe, None)
    print(f"  every reading: {win.sum()} of {T.n_states} states winning")
    L, ctrl, win_l = solve(T, safe, ReadingLosses.in_window(2, 4))
    same = "equal" if np.array_equal(win, win_l) else f"{int((win & ~win_l).sum())} states fewer"
    print(f"  (4, 2)-firm:   {win_l.sum()} winning ({same}; source: equal)")
    never = ReadingLosses((0,), (0,), name="nothing arrives again")
    L0, blind, win_0 = solve(T, safe, never)
    print(f"  only the first reading: {win_0.sum()} winning")
    print(
        f"  start (5, 7, 4), past the crossing after: {crossing_time(T, None, full, (0,))} "
        f"periods with every reading, {crossing_time(T, L, ctrl, (1, 1, 0, 0))} with readings "
        f"missing, {crossing_time(T, L0, blind, (1,))} with only the first one (source: never)"
    )


if __name__ == "__main__":
    main()
