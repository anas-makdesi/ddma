"""Control what leaves a pipe with two taps, with a finite model that has no error.

Water flows at 1 m/s through a pipe. Every 25 s the water that enters is set to 15 or 60 degrees.
There is a tap at 50 m and one at the outlet, and exactly one of them should be hot at any time.

1. Pipe of 100 m: ``small_system`` returns the last four choices, 2^4 = 16 states, with error 0. The
   goal can be kept for ever from 4 of them.
2. Pipe of 110 m: the way takes 4.4 periods. The last five choices are needed (32 states). At the
   sampling instants the goal can be kept, from 8 states. But 10 s later the outlet changes and the
   other tap does not. With this moment included, no state is left.
3. A second computation moves pieces of 1 m by 1 m every second and looks at both taps every second.

Run: python examples/pipe.py (about 2 seconds).
"""

import numpy as np

import ddma
from ddma.core import PipeFlow, small_system
from ddma.methods.product_grid import product_grid

COLD, HOT = 15.0, 60.0


def one_hot(y):
    """Whether exactly one of the two taps is hot; ``y`` (k, 2 j): j moments, both taps each."""
    hot = np.asarray(y).reshape(len(y), -1, 2) == HOT
    return np.all(hot.sum(axis=2) == 1, axis=1)


def solve(pipe):
    """``(small, grid, controller)`` for the goal at the points of ``pipe``."""
    small = small_system(pipe)
    grid = product_grid(small.system, ())  # the states are exact values: nothing to divide
    states, _ = grid.X.cell_boxes(np.arange(grid.n_states))
    return small, grid, ddma.safety(grid, one_hot(states @ small.system.C.T))


def every_second(pipe, small, grid, controller, periods=40, seed=0):
    """Run the controller on a pipe made of pieces of 1 m. Returns the share of all seconds in which
    exactly one tap was hot, at the sampling instants and at all times."""
    rng, tau = np.random.default_rng(seed), int(pipe.period)
    first = rng.choice(np.flatnonzero(controller.domain))
    choices = list(grid.X.cell_boxes([first])[0][0][::-1])  # oldest first
    pieces, taps = np.full(int(pipe.length), COLD), [50, int(pipe.length)]
    good = []
    for k in range(small.memory + periods):
        if k >= small.memory:
            q = int(grid.X.index_of([choices[::-1][: small.memory]])[0])
            choices.append(float(grid.U.points[rng.choice(controller.allowed_inputs(q)), 0]))
        for _ in range(tau):
            if k >= small.memory:
                good.append(np.sum(pieces[np.array(taps) - 1] == HOT) == 1)
            pieces = np.concatenate([[choices[k]], pieces[:-1]])
    good = np.array(good).reshape(periods, tau)
    return good[:, 0].mean(), good.mean()


def main():
    """Print the steps of the module docstring; returns the numbers."""
    out = {}
    for length in (100, 110):
        pipe = PipeFlow(length=length, speed=1, period=25, inputs=[COLD, HOT], points=[50, length])
        small, grid, controller = solve(pipe)
        wins = int(controller.domain.sum())
        way = float(pipe.travel_periods())
        print(f"{length} m: the way takes {way:g} periods, the taps show the choices from "
              f"{pipe.delays} periods ago")  # fmt: skip
        print(f"  {grid.n_states} states, error {small.error:g}; goal kept at the instants "
              f"from {wins}")  # fmt: skip
        instants, always = every_second(pipe, small, grid, controller)
        print(f"  pieces of 1 m: goal true at {instants:.0%} of the instants, {always:.0%} of the "
              "seconds")  # fmt: skip
        out[length] = (grid.n_states, wins, instants, always)
    # what the taps show 10 s after an instant, the points 10 m before them show at the instant
    _, _, controller = solve(pipe.seen_at([50, 110, 40, 100]))
    out["always"] = int(controller.domain.sum())
    print(f"110 m, with the moment 10 s later: goal kept from {out['always']} states")
    return out


if __name__ == "__main__":
    main()
