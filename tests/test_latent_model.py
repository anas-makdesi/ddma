"""Latent models of controlled systems and the bounds on their error (ddma.methods.latent_model,
Delgrange, Nowé and Pérez 2022), on small systems whose exact values are known."""

import itertools

import numpy as np
import pytest

from ddma.core import MarkovTransitions
from ddma.methods import latent_model as lm

RNG = np.random.default_rng(3)


def random_case(seed, n=6, k=3, m=2, close=0.0):
    """A finite system P (n, m, n), a map phi onto k latent states, a latent model and policy.
    ``close``: 1 makes the model the best one for phi (averaged over the long run)."""
    rng = np.random.default_rng(seed)
    phi = np.r_[np.arange(k), rng.integers(0, k, n - k)]
    P = rng.dirichlet(np.full(n, 0.5), (n, m))
    pi = rng.dirichlet(np.ones(m), k)
    Pb = rng.dirichlet(np.full(k, 0.5), (k, m))
    R = rng.uniform(-0.5, 0.5, (n, m))
    lift = np.eye(k)[phi]  # (n, k)
    if close:
        for z in range(k):
            Pb[z] = close * (P[phi == z] @ lift).mean(axis=0) + (1 - close) * Pb[z]
    Rb = np.array([R[phi == z].mean(axis=0) for z in range(k)])
    return P, phi, lift, pi, Pb, R, Rb


def exact(P, phi, lift, pi, Pb, R, Rb):
    """Closed loop of the system, long-run distribution, exact losses and the sampled loss."""
    n = len(phi)
    w = pi[phi]
    C = np.einsum("xa,xay->xy", w, P)
    xi = np.linalg.lstsq(np.vstack([C.T - np.eye(n), np.ones(n)]), np.r_[np.zeros(n), 1], None)[0]
    pushed = P @ lift
    tv = 0.5 * np.abs(pushed - Pb[phi]).sum(axis=2)
    L_P = float(xi @ (w * tv).sum(axis=1))
    L_R = float(xi @ (w * np.abs(R - Rb[phi])).sum(axis=1))
    sampled = float(xi @ (w * (1 - (pushed * Pb[phi]).sum(axis=2))).sum(axis=1))
    return C, xi, L_P, L_R, sampled


def model(pi, Pb, Rb=None):
    return lm.LatentModel(MarkovTransitions.from_dense(Pb), pi, Rb)


@pytest.mark.parametrize("seed", range(12))
def test_long_run_bounds_hold_on_random_systems(seed):
    P, phi, lift, pi, Pb, R, Rb = case = random_case(seed, close=0.9)
    C, xi, L_P, L_R, sampled = exact(*case)
    assert sampled >= L_P - 1e-12
    M = model(pi, Pb, Rb)
    g = 0.8
    # discounted reach-avoid with target {0} and avoid {1}
    T, A = np.arange(3) == 0, np.arange(3) == 1
    Vb = M.reach(T, A, discount=g)
    free = ~(T | A)[phi]
    V = np.where(T[phi], 1.0, 0.0)
    at = np.flatnonzero(free)
    if at.size:
        V[at] = np.linalg.solve(np.eye(at.size) - g * C[np.ix_(at, at)], g * (C @ V)[at])
    gap = xi @ np.abs(V - Vb[phi])
    assert gap <= lm.reach_gap(L_P, g).value + 1e-12
    # rewards
    W = np.linalg.solve(np.eye(6) - g * C, (pi[phi] * R).sum(axis=1))
    Wb = M.returns(g)
    assert np.allclose(Wb, (pi * Rb).sum(axis=1) + g * np.einsum("za,zay->zy", pi, Pb) @ Wb)
    assert xi @ np.abs(W - Wb[phi]) <= lm.return_gap(L_R, L_P, g, Wb).value + 1e-12


@pytest.mark.parametrize("seed", range(3))
def test_bisimulation_distance(seed):
    """The pseudometric by iteration, with transport costs from linear programs."""
    from scipy.optimize import linprog

    case = P, phi, lift, pi, Pb, R, Rb = random_case(seed, n=4, k=2, close=0.95)
    C, xi, L_P, L_R, _ = exact(*case)
    Q = np.zeros((6, 6))  # system and model side by side
    Q[:4, :4], Q[4:, 4:] = C, np.einsum("za,zay->zy", pi, Pb)
    r = np.r_[(pi[phi] * R).sum(axis=1), (pi * Rb).sum(axis=1)]
    eq = np.vstack([np.kron(np.eye(6), np.ones(6)), np.kron(np.ones(6), np.eye(6))])
    g, d = 0.6, np.zeros((6, 6))
    for _ in range(14):
        new = np.zeros((6, 6))
        for i, j in itertools.combinations(range(6), 2):
            cost = linprog(d.ravel(), A_eq=eq, b_eq=np.r_[Q[i], Q[j]]).fun
            new[i, j] = new[j, i] = (1 - g) * abs(r[i] - r[j]) + g * cost
        d = new
    average = xi @ d[np.arange(4), 4 + phi]  # at most g**14 below the limit
    bound = lm.bisimulation_gap(L_R, L_P, g, np.ptp(r[4:]))
    # averages that rounding puts just above the largest range are accepted
    full = lm.bisimulation_gap(L_R, L_P, g, 1.0 + 4e-16)
    assert full.value == lm.bisimulation_gap(L_R, L_P, g, 1.0).value
    with pytest.raises(ValueError, match="reward_range"):
        lm.bisimulation_gap(L_R, L_P, g, 1.1)
    assert 0 < average <= bound.value + 1e-9
    assert bound.guarantee.status == "published"


def test_printed_reward_constant_is_too_small():
    """Two states that switch with probability 0.01, a model that never switches."""
    P = np.array([[0.99, 0.01], [0.01, 0.99]])
    r, g = np.array([0.5, -0.5]), 0.9
    M = model(np.ones((2, 1)), np.eye(2)[:, None, :], r[:, None])
    V, Vb = np.linalg.solve(np.eye(2) - g * P, r), M.returns(g)
    gap = np.abs(V - Vb).mean()  # the long-run distribution is uniform
    printed = g * 0.01 * min(0.5 / (1 - g), np.inf) / (1 - g)  # K_P = 1: only the first branch
    assert gap == pytest.approx(0.7627, abs=1e-4)
    assert printed == pytest.approx(0.45)
    bound = lm.return_gap(0.0, 0.01, g, Vb)
    assert printed < gap < bound.value == pytest.approx(0.9)
    assert bound.guarantee.status == "new_unproven"


def all_paths(P, phi, pi, Pb, start, N):
    """Law of (z_0, a_0, ..., z_N) on the system and the model, and E prod m_t with both kinds of
    match, by enumeration."""
    n, k, m = len(phi), len(pi), pi.shape[1]
    lift = np.eye(k)[phi]
    pushed = P @ lift
    true, mod, plain, best = {}, {}, 0.0, 0.0
    for xs in itertools.product(range(n), repeat=N + 1):
        for acts in itertools.product(range(m), repeat=N):
            z = phi[list(xs)]
            p, a, b = start[xs[0]], 1.0, 1.0
            for t in range(N):
                p *= pi[z[t], acts[t]] * P[xs[t], acts[t], xs[t + 1]]
                q = Pb[z[t], acts[t], z[t + 1]]
                a *= q
                b *= min(1.0, q / pushed[xs[t], acts[t], z[t + 1]])
            key = (tuple(z), acts)
            true[key] = true.get(key, 0.0) + p
            plain, best = plain + p * a, best + p * b
    first = np.bincount(phi, start, k)
    for key in true:
        z, acts = key
        q = first[z[0]]
        for t in range(N):
            q *= pi[z[t], acts[t]] * Pb[z[t], acts[t], z[t + 1]]
        mod[key] = q
    return true, mod, plain, best


@pytest.mark.parametrize("seed", range(6))
def test_path_bound_covers_every_property(seed):
    """The largest difference over all properties is the total variation distance."""
    P, phi, _, pi, Pb, _, _ = random_case(seed, n=4, k=2, close=0.95)
    start = np.array([0.4, 0.3, 0.2, 0.1])
    true, mod, plain, best = all_paths(P, phi, pi, Pb, start, 3)
    assert sum(true.values()) == pytest.approx(1.0)
    worst = sum(max(true[k] - mod[k], 0.0) for k in true)
    assert worst <= 1 - best + 1e-12
    assert best >= plain


def test_path_gap_from_runs():
    match = np.array([0.5, 0.9, 1.0, 0.8, 0.8])
    run = np.array([7, 2, 7, 2, 2])
    r = np.sqrt(np.log(20) / 4)
    b = lm.path_gap(match, run, 0.95, horizon=2)
    assert b.value == pytest.approx(min(1.0, 1 - (0.5 * 1.0 + 0.9 * 0.8) / 2 + r))
    # runs that are too short count as lost, unless the path stands still after them
    many = np.repeat(np.arange(4000), 2), np.full(8000, 0.9)
    rad = np.sqrt(np.log(20) / 8000)
    assert lm.path_gap(many[1], many[0], 0.95, horizon=3).value == 1.0
    done = lm.path_gap(many[1], many[0], 0.95, horizon=3, finished=np.arange(4000))
    assert done.value == pytest.approx(1 - 0.81 + rad)
    g = 0.7
    d = lm.path_gap(many[1], many[0], 0.95, discount=g, finished=np.arange(4000))
    X = (1 - g) * (1 + g * 0.9) + g**2 * 0.81
    assert d.value == pytest.approx(1 - X + rad)
    lost = lm.path_gap(many[1], many[0], 0.95, discount=g)
    assert lost.value == pytest.approx(1 - (1 - g) * (1 + g * 0.9 + g**2 * 0.81) + rad)
    assert d.guarantee.confidence == 0.95 and d.guarantee.status == "new_unproven"
    # runs that ended before their first step still count
    half = lm.path_gap(np.ones(500), np.arange(500), 0.95, horizon=1, n_runs=1000)
    assert half.value == pytest.approx(0.5 + np.sqrt(np.log(20) / 2000))
    with pytest.raises(ValueError, match="either"):
        lm.path_gap(match, run, 0.95)


def test_steps_of_one_run_are_not_draws():
    """The source's bound, applied to one run as printed: a chain that almost never switches."""
    T = lm.samples_needed(0.01, 0.955)
    assert T == 22437
    stays = (1 - 1e-6) ** T  # the run then sees one state only, with a loss of 0 or 1
    assert stays > 0.97  # true average 1/2: wrong by 1/2 far more often than 4.5 percent


def test_cycles_cover_the_loss():
    """Restarting system: cycles of 1 or 10 steps, loss 1 in the long ones only."""
    rng = np.random.default_rng(0)
    p, H, n = 0.3, 10, 400
    L = p * H / (p * H + (1 - p))
    fails, tight = 0, []
    for _ in range(300):
        long = rng.random(n) < p
        length = np.where(long, H, 1)
        b = lm.loss_from_cycles(np.repeat(long, length), np.repeat(np.arange(n), length), H, 0.9)
        fails += b.upper < L
        tight.append(b.upper)
    assert fails <= 0.1 * 300
    assert np.mean(tight) < L + 0.2
    with pytest.raises(ValueError, match="max_length"):
        lm.loss_from_cycles(np.ones(5), np.zeros(5), 4, 0.9)


def test_estimate_and_lookup():
    z, a = RNG.integers(0, 5, 500), RNG.integers(0, 2, 500)
    z[z == 3], a[z == 1] = 2, 0  # state 3 is never left, pair (1, 1) never seen
    y = RNG.integers(0, 5, 500)
    P = lm.estimate_transitions(z, a, y, 5, 2)
    counts = np.zeros((5, 2, 5))
    np.add.at(counts, (z, a, y), 1)
    dense = np.stack([P.row(k) for k in range(10)]).reshape(5, 2, 5)
    seen = counts.sum(axis=2) > 0
    assert np.allclose(dense[seen], (counts / np.maximum(counts.sum(2, keepdims=True), 1))[seen])
    assert np.array_equal(dense[3], np.eye(5)[[3, 3]]) and np.array_equal(dense[1, 1], np.eye(5)[1])
    pi = RNG.dirichlet(np.ones(2), 5)
    M = lm.LatentModel(P, pi)
    zz, aa, yy = (v.ravel() for v in np.meshgrid(range(5), range(2), range(5), indexing="ij"))
    assert np.allclose(M.probability(zz, aa, yy), dense.ravel())
    chain = np.stack([M.chain().row(k) for k in range(5)])
    assert np.allclose(chain, np.einsum("za,zay->zy", pi, dense))


def test_iteration_agrees_with_direct_solution(monkeypatch):
    _, _, _, pi, Pb, _, Rb = random_case(5)
    M = model(pi, Pb, Rb)
    T = np.arange(3) == 0
    direct = M.reach(T, discount=0.95), M.returns(0.95)
    monkeypatch.setattr(lm, "_DENSE", 0)
    assert np.allclose(direct[0], M.reach(T, discount=0.95), atol=1e-10)
    assert np.allclose(direct[1], M.returns(0.95), atol=1e-10)
    # a discount is an end that comes with probability 1 - g in every step
    ends = np.zeros((4, 1, 4))
    ends[:3, 0, :3] = 0.95 * np.einsum("za,zay->zy", pi, Pb)
    ends[:3, 0, 3], ends[3, 0, 3] = 0.05, 1.0
    r = MarkovTransitions.from_dense(ends).reach_avoid_probability(np.r_[T, False], None, 2000)
    assert np.allclose(r.lower[:3], direct[0], atol=1e-9)


def test_guarantee_labels_and_shares():
    b = lm.reach_gap(0.001, 0.9)
    assert b.value == pytest.approx(0.009) and not b.trivial
    assert b.guarantee.status == "published" and b.guarantee.overall_confidence() == 1.0
    assert b.share(0.1) == pytest.approx(0.09)
    draws = lm.loss_from_draws(np.zeros(1000), 0.99)
    assert lm.reach_gap(draws, 0.9).guarantee.overall_confidence() == pytest.approx(0.99)
    cycles = lm.loss_from_cycles(np.zeros(1000), np.arange(1000), 1, 0.99)
    assert lm.reach_gap(cycles, 0.9).guarantee.status == "new_unproven"
    names = [{a.name for a in lm.reach_gap(b, 0.9).guarantee.assumptions} for b in (draws, cycles)]
    assert "independent_draws" in names[0] and "independent_cycles" in names[1]
    assert all("model_fixed_before" in n for n in names)
    assert lm.reach_gap(0.011, 0.99).trivial and not lm.reach_gap(0.0100, 0.99).trivial
    assert b.guarantee.to_dict()["claim"]["over"] == "long_run"


def test_rounding_in_the_closed_loop():
    """Policies over many actions that all lead to the same state."""
    pi = np.random.default_rng(0).dirichlet(np.ones(7), 3000)
    none = np.zeros(0, int)
    M = lm.LatentModel(lm.estimate_transitions(none, none, none, 3000, 7), pi)
    assert np.allclose(M.chain().table()[2], 1.0)


def test_refusals():
    pi, P = np.full((2, 2), 0.5), np.zeros((2, 2, 2))
    P[:, 0, 0] = 1.0
    with pytest.raises(ValueError, match="does not allow"):
        lm.LatentModel(MarkovTransitions.from_dense(P), pi)
    P[:, 1, 1] = 1.0
    M = lm.LatentModel(MarkovTransitions.from_dense(P), pi)
    with pytest.raises(ValueError, match="no rewards"):
        M.returns(0.9)
    with pytest.raises(ValueError, match="either"):
        M.reach([True, False])
    with pytest.raises(ValueError, match="sum to 1"):
        lm.LatentModel(MarkovTransitions.from_dense(P), pi / 2)
    with pytest.raises(ValueError, match="discount"):
        lm.reach_gap(0.1, 1.0)
    with pytest.raises(ValueError, match="integer"):
        lm.estimate_transitions(np.zeros(2), np.zeros(2, int), np.zeros(2, int), 2, 1)
