"""Bertsekas, Dynamic Programming and Optimal Control, Vol. I, 4th ed. (2017), Example 1.3.2:
inventory control with random demand (``bertsekas2017dynamic``), solved by
``ddma.core.expected_cost``.

The source's problem: stock x in {0, 1, 2}, order u >= 0 with x + u <= 2, demand w = 0, 1, 2 with
probability 0.1, 0.7, 0.2, next stock max(0, x + u - w) (unmet demand is lost), cost
u + (x + u - w)^2 per step, no terminal cost, N = 3 steps. It prints the smallest expected cost
and the best order for every step and stock; all nine pairs are checked here.

The cost of a step depends on the demand, which the next stock does not always reveal (demand 1
and 2 both empty a stock of 1). Two finite models give it to the solver:

1. states = stock, and the running cost of a pair is its mean over the demand;
2. states = (stock, last demand), so the running cost is a function of the transition.

ddma's own addition (not in the source): each demand probability is only known to within 0.05.
Model 2 with intervals then gives the smallest expected cost that can be guaranteed, and a
number that no ordering rule can beat.

Run:  python reproductions/book2017_bertsekas_inventory.py
"""

import numpy as np

from ddma.core import FiniteCosts, IntervalTransitions, MarkovTransitions, expected_cost

DEMAND = np.array([0.1, 0.7, 0.2])
N = 3
#: printed in the source: rows k = 0, 1, 2 (N - k steps left), columns stock 0, 1, 2
COST = np.array([[3.7, 2.7, 2.818], [2.5, 1.5, 1.68], [1.3, 0.3, 1.1]])
ORDER = np.array([[1, 0, 0]] * 3)


def step_cost(x, u, w):
    """u + (x + u - w)^2."""
    return u + (x + u - w) ** 2


def stock_model():
    """Model 1: ``(MarkovTransitions, FiniteCosts)`` with the stock as state."""
    P, cost = np.zeros((3, 3, 3)), np.zeros((3, 3))
    for x in range(3):
        for u in range(3 - x):
            for w, p in enumerate(DEMAND):
                P[x, u, max(0, x + u - w)] += p
                cost[x, u] += p * step_cost(x, u, w)
    return MarkovTransitions.from_dense(P), FiniteCosts(np.zeros(3), cost)


def demand_model(lower=DEMAND, upper=DEMAND):
    """Model 2: ``(IntervalTransitions, FiniteCosts)`` with state 3 * stock + last demand and the
    demand probabilities between ``lower`` and ``upper``."""
    lo, hi = np.zeros((9, 3, 9)), np.zeros((9, 3, 9))
    for q in range(9):
        for u in range(3 - q // 3):
            for w in range(3):
                to = 3 * max(0, q // 3 + u - w) + w
                lo[q, u, to], hi[q, u, to] = lower[w], upper[w]

    def running(q, u, successors):
        return step_cost(q // 3, u, np.asarray(successors) % 3)

    return IntervalTransitions.from_dense(lo, hi), FiniteCosts(np.zeros(9), running)


def main():
    model, costs = stock_model()
    model2, costs2 = demand_model()
    print("Example 1.3.2, inventory control: smallest expected cost (best order)")
    print("  step  stock 0        stock 1        stock 2")
    for k in range(N):
        r = expected_cost(model, costs, N - k, may_stop=False)
        r2 = expected_cost(model2, costs2, N - k, may_stop=False)
        for got in (r.lower, r.upper, r2.lower[::3], r2.upper[::3]):
            np.testing.assert_allclose(got, COST[k], rtol=0, atol=1e-9)
        np.testing.assert_array_equal(r.policy[0], ORDER[k])
        np.testing.assert_array_equal(r2.policy[0][::3], ORDER[k])
        print(f"  {k}     " + "      ".join(f"{v:.3f} ({u})" for v, u in zip(r.upper, r.policy[0])))
    print("  all nine costs and orders equal the printed ones, with both models")

    r = expected_cost(*demand_model(DEMAND - 0.05, DEMAND + 0.05), N, may_stop=False)
    print("Demand probabilities known to within 0.05 (ddma's addition), 3 steps")
    for x in range(3):
        print(
            f"  stock {x}: expected cost at most {r.upper[3 * x]:.3f} guaranteed, "
            f"below {r.lower[3 * x]:.3f} impossible"
        )


if __name__ == "__main__":
    main()
