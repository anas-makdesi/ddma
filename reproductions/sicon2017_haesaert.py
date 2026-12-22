"""Control of random systems through smaller models (Haesaert, Soudjani and Abate 2017,
SIAM J. Control Optim. 55(4), Sec. 5 and App. A).

Part A, first case study (two heated zones, controlled through a model without noise):

1. delta for epsilon = 0.16 (printed 0.073) and points of Fig. 2. The printed number is the
   probability that w leaves a ball; the exact probability is three times smaller.
2. The refined controller over 200 steps (Fig. 3): how often the two systems separate (printed: 4
   times in one run, at most 15 expected). ddma makes the controller of the noise-free model with
   its own grid abstraction, in place of PESSOA.

Part B, second case study (office building, 5 states):

3. Table 1 (= Table 2): epsilon for delta = 10^(-k/3), with the printed gains. The text says "2
   degrees of freedom"; the table needs 3.
4. The probability of |y| < 0.5 for 6 steps through M2 (printed 0.6844 from the origin and 0.6704
   from the edge; simulated 0.999 and 0.9987). ddma uses intervals in place of FAUST^2.
5. The same with gains and M computed together by ddma.
6. The feedback F of App. A: A - B F is meant, not A + B F.

Not reproduced (docs/REPRODUCTION.md): the column delta = 1 of Table 1, FAUST^2's own numbers
0.8412 and 0.0983, the noise sequence of Fig. 3.

Run: python reproductions/sicon2017_haesaert.py          (about half a minute)
"""

import numpy as np

import ddma
from ddma import benchmarks, core
from ddma.methods.linear_gaussian_reduction import (
    LinearGaussianSystem,
    decoupled,
    matching_maps,
    reduced_relation,
)
from ddma.methods.symbolic import build_box_abstraction

TABLE = {
    "M1": [0.1233, 0.4803, 0.6247, 0.7347, 0.827, 0.9082, 0.9816, 1.049, 1.112, 1.171],
    "M2": [0.01445, 0.1037, 0.132, 0.1534, 0.1714, 0.1871, 0.2014, 0.2145, 0.2267, 0.2381],
    "M3": [0.05206, 0.7612, 0.997, 1.175, 1.325, 1.456, 1.575, 1.684, 1.785, 1.881],
    "M4": [0.1839, 0.3029, 0.3358, 0.3604, 0.3809, 0.3988, 0.415, 0.4298, 0.4435, 0.4564],
}
DELTAS = 10.0 ** (-np.arange(10) / 3)


def whole(n):
    return core.Box(np.full(n, -np.inf), np.full(n, np.inf))


# ------------------------------------------------------------------ Part A


def two_zones():
    """The benchmark and its noise-free two-state model, with the source's relation: identity P
    on the zones, u = u_a + B^-1 (A_a x_a - [A]x), M = C'C."""
    b = benchmarks.get("two_zone_heating_haesaert")
    conc = LinearGaussianSystem(b.setup["nominal"], b.setup["noise_matrix"])
    A, B, C, _ = conc.matrices
    model = core.LinearSystem(A[:2, :2], B[:2], whole(2), b.setup["abstract_inputs"], C=np.eye(2))
    abst = LinearGaussianSystem(model, np.zeros((2, 3)))
    maps = {
        "P": np.eye(3, 2), "Q": np.zeros((2, 2)), "R": np.eye(2),
        "K": -np.linalg.solve(B[:2], A[:2]), "M": C.T @ C,
    }  # fmt: skip
    return b, conc, abst, maps


class ReachAndStay:
    """Controller of the noise-free model: reach the shrunk target, then stay in it, from ddma's
    grid abstraction (box images of a monotone linear map)."""

    def __init__(self, abst, target, cells_in_target=4):
        A, B, _, _ = abst.matrices
        width = (target.hi - target.lo) / cells_in_target
        below = np.ceil((target.lo - 13.0) / width).astype(int)
        above = np.ceil((22.0 - target.hi) / width).astype(int)
        lo, n = target.lo - below * width, below + cells_in_target + above
        X = ddma.RectangularPartition.uniform(lo, lo + n * width, n)
        U = np.stack(np.meshgrid(*[np.linspace(10, 30, 21)] * 2, indexing="ij"), -1).reshape(-1, 2)

        def image(lo, hi, u):
            return lo @ A.T + u @ B.T, hi @ A.T + u @ B.T

        grid = build_box_abstraction(image, core.Box(lo, lo + n * width), U, X)
        c_lo, c_hi = X.cell_boxes(np.arange(X.n_cells))
        inside = np.all((c_lo >= target.lo - 1e-9) & (c_hi <= target.hi + 1e-9), axis=1)
        self.stay = ddma.safety(grid, inside)
        self.reach = ddma.reach_avoid(grid, self.stay.domain)
        self.size = X.n_cells, len(U), int(self.stay.domain.sum())

    def choose(self, x_a, t, pick, rng):
        u = self.stay(x_a)
        return self.reach(x_a) if u is None else u

    def model_state(self, x_a):
        return 0


def part_a():
    b, conc, abst, maps = two_zones()
    print("Part A: two heated zones, controlled through the noise-free model")
    print("1. delta against epsilon (Fig. 2); printed: (0.16, 0.073)")
    for eps in (0.05, 0.10, 0.16, 0.20, 0.30):
        ball = reduced_relation(conc, abst, epsilon=eps, **maps).delta
        exact = reduced_relation(conc, abst, epsilon=eps, tail="exact", **maps).delta
        print(f"  epsilon {eps:.2f}: ball of w {ball:.4f}, exact {exact:.4f}")

    r = reduced_relation(conc, abst, epsilon=0.16, tail="exact", **maps)
    zone = b.spec.sets["target"]
    target = core.Box(zone.lo[:2] + r.epsilon, zone.hi[:2] - r.epsilon)
    inner = ReachAndStay(abst, target)
    print("2. Refined controller, 200 steps from (16, 14, -5)")
    print(f"  grid {inner.size[0]} cells, {inner.size[1]} inputs, {inner.size[2]} cells to stay in")
    a = r.as_abstraction()
    policy = core.RememberingPolicy(a, inner=inner, resume=True)
    runs, left, inside, arrive = 200, [], [], 0
    rng = np.random.default_rng(2017)
    for _ in range(runs):
        x = b.sets["X0"].lo
        x_a = policy.start(x)
        count, ok = 0, []
        for t in range(200):
            u, u_a = policy.choose(x, t, x_a)
            new = conc.system.sample_step(rng, x, u)
            planned = a.relation.witness.next_abstract_state(rng, new, x, x_a, u_a, u)
            count += not a.relation.witness.contains(new, planned)
            x_a, x = policy.update(rng, new, x, x_a, u_a, u), new
            ok.append(np.all((x[:2] >= zone.lo[:2]) & (x[:2] <= zone.hi[:2])))
        left.append(count)
        first = next(t for t in range(200) if ok[t])
        arrive = max(arrive, first + 1)
        inside.append(np.mean(ok[60:]))
    print(
        f"  separations per run: mean {np.mean(left):.2f} over {runs} runs; expected "
        f"{200 * r.delta:.2f} (exact), at most {200 * 0.0734:.1f} (ball); printed: 4 in one run"
    )
    print(f"  first time in the target: at most {arrive} steps")
    print(f"  share of steps 61 to 200 in [20.5, 21]^2: {np.mean(inside):.4f}")


# ------------------------------------------------------------------ Part B


def office():
    b = benchmarks.get("office_building_haesaert")
    conc = LinearGaussianSystem(b.setup["nominal"], b.setup["noise_matrix"])
    bound = b.setup["abstract_input_bound"]
    small = {}
    for name, m in b.setup["reduced_models"].items():
        n = len(m["A"])
        s = core.LinearSystem(m["A"], m["B"], whole(n), core.Box([-bound], [bound]), C=m["C"])
        small[name] = LinearGaussianSystem(s, m["G"])
    return b, conc, small


def bounds_through(relation, small, cells=30, others=12, inputs=9):
    """Bounds on |y| < 0.5 for 6 steps, with a grid model of the decoupled smaller system
    ``small`` (y is its first coordinate)."""
    inner, outer = 0.5 - relation.epsilon, 0.5 + relation.epsilon
    y = np.r_[-3.0, -outer, np.linspace(-inner, inner, cells + 1), outer, 3.0]
    grid = ddma.RectangularPartition([y, np.linspace(-0.25, 0.25, others + 1)])
    u = core.FinitePointPartition(np.linspace(-0.2, 0.2, inputs)[:, None])
    model = core.interval_abstraction(small.system, grid, u)
    return core.probability_bounds(
        relation.as_abstraction(),
        6,
        safe=core.Box([-0.5], [0.5]),  # ddma shrinks it by epsilon for the model
        model=model,
        recovery=lambda x, t: np.zeros(1),
    )


def simulate(bounds, relation, x0, x_a0, runs, seed):
    """Shares of runs with |y| <= 0.5, and with |y_a| and |y| <= 0.5 - epsilon, for 6 steps; all
    runs at once, the memory never reset (as in the source's comparison)."""
    a, inner = bounds.controller.abstraction, bounds.controller.inner
    w, face = a.relation.witness, a.relation.interface
    q_of, table = inner.abstraction.relation.witness.abstract_state, inner.policy
    points = inner.abstraction.relation.interface
    n_p = int(table.max()) + 1
    values = np.array([np.ravel(points.concrete_inputs(None, 0, p).points)[0] for p in range(n_p)])
    rng = np.random.default_rng(seed)
    x, x_a = np.tile(x0, (runs, 1)), np.tile(x_a0, (runs, 1))
    C, Ca = relation.concrete.matrices[2], relation.abstract.matrices[2]
    small = 0.5 - relation.epsilon
    ok = np.ones((3, runs), bool)
    A, B, _, G = relation.concrete.matrices
    for t in range(7):
        y, y_a = (x @ C.T)[:, 0], (x_a @ Ca.T)[:, 0]
        for row, inside in zip(ok, (abs(y) <= 0.5, abs(y_a) <= small, abs(y) <= small)):
            row &= inside
        if t == 6:
            break
        p = table[t, q_of(x_a)]
        u_a = np.where(p >= 0, values[np.maximum(p, 0)], 0.0)[:, None]
        u = u_a @ face.R.T + x_a @ face.Q.T + (x - x_a @ face.P.T) @ face.K.T
        new = x @ A.T + u @ B.T + rng.standard_normal((runs, G.shape[1])) @ G.T
        x_a = w.next_abstract_state(rng, new, x, x_a, u_a, u)
        x = new
    return ok.mean(axis=1)


def show(name, relation, small, T, printed=None):
    b = bounds_through(relation, small)
    P, w = relation.P, relation.as_abstraction().relation.witness
    gamma = 1 - (1 - relation.delta) ** 6
    # a tiny epsilon found by the solver depends on its rounding: printed rounded up
    tiny = relation.epsilon <= 0.005
    eps = "below 0.005" if tiny else f"{relation.epsilon:.4f}"
    print(f"  {name}: epsilon {eps}, delta {relation.delta:g}, gamma {gamma:.4f}")
    edge = T @ np.array([-0.4229, -0.2986])
    for where, z in (("origin", np.zeros(2)), ("edge", edge)):
        x0 = P @ z
        assert w.contains(x0, z)
        q = b.controller.inner.model_state(z)
        low = f"{np.floor(1000 * b.lower[q]) / 1000:.3f}" if tiny else f"{b.lower[q]:.4f}"
        sim = simulate(b, relation, x0, z, 100_000, 5)
        print(
            f"    from the {where}: at least {low}; simulated: building {sim[0]:.3f}; "
            f"in the smaller set: model {sim[1]:.3f}, building {sim[2]:.3f}"
        )
    return b


def part_b():
    b, conc, small = office()
    print("Part B: office building, 5 states")
    print("3. Table 1: epsilon for delta = 10^(-k/3), k = 1..9 (printed / printed M / M computed)")
    printed = b.setup["reduced_models"]
    for name, model in small.items():
        m = printed[name]
        gains = {"K": m["K"], "R": m["R"]}  # P and Q are solved for: the printed ones are rounded
        ours = []
        for d in DELTAS[1:]:
            try:
                ours.append(reduced_relation(conc, model, delta=d, M=m["M"], **gains).epsilon)
            except ValueError:  # M3: the printed M misses M >= C'C by rounding
                ours.append(np.nan)
        # M computed for delta = 0.01, as in the source, then kept
        best = reduced_relation(conc, model, delta=0.01, **gains)
        last = reduced_relation(conc, model, delta=DELTAS[-1], M=best.M, **gains).epsilon
        print(f"  {name} printed  " + " ".join(f"{v:.4f}" for v in TABLE[name][1:]))
        if np.isnan(ours[0]):
            print("     printed M  refused: M >= C'C fails by the rounding of the printed digits")
        else:
            print("     printed M  " + " ".join(f"{v:.4f}" for v in ours))
        # two digits: further ones depend on the rounding of the solver
        print(f"     computed M {best.epsilon:.2f} for delta 0.01, {last:.2f} for delta 0.001")

    M2 = small["M2"]
    z, T = decoupled(M2)
    Ti = np.linalg.inv(T)
    m = printed["M2"]
    P, Q = matching_maps(conc, M2)
    print("4. |y| < 0.5 for 6 steps through M2 with the source's epsilon and delta")
    print("  printed: at least 0.6844 (origin), 0.6704 (edge); simulated 0.9990, 0.9987;")
    print("  in the smaller set: model 0.8581, 0.8430, building 0.8605 (origin)")
    check = reduced_relation(
        conc, z, epsilon=0.2014, K=m["K"], R=m["R"], M=m["M"], P=P @ Ti, Q=Q @ Ti
    )
    print(f"  delta that ddma proves for epsilon 0.2014 with the printed M: {check.delta:.5f}")
    show("printed gains", check, z, T)
    print("5. The same with K, R and M computed together")
    for d in (1e-2, 1e-6):
        show("computed gains", reduced_relation(conc, z, delta=d), z, T)

    A, B, _, _ = conc.matrices
    F = np.array([[0.4846, 0.3986, 0.8535, 0.5639, 0.002425]])
    radius = [np.abs(np.linalg.eigvals(A + s * B @ F)).max() for s in (1, -1)]
    print(f"6. Spectral radius: A + B F {radius[0]:.3f}, A - B F {radius[1]:.3f}")


if __name__ == "__main__":
    part_a()
    part_b()
