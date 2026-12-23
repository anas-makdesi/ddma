"""Small random models learned from reinforcement learning controllers (Delgrange, Nowé and Pérez
2022).

The source trains a controller for five Gym systems, turns it into a finite random model with
2^9 to 2^16 states (Sec. 4), and reports in Fig. 2 the loss, the one-step errors of the model and
the return of the controller that sees the finite states only. It prints no table of these
results; the statements in its Sec. 5 are checked here:

- the transition loss reaches [1/5, 3/5] for most systems, with a low reward loss;
- the latent controller reaches the return of the original one;
- drawing steps uniformly from the memory makes the map collapse to few latent states.

Then the guarantees are evaluated with the numbers obtained: what the bounds say at a
discount of 0.99, what they say with a confidence that is valid, and for which horizons the
model can be trusted.

The four systems without a physics engine are written out below (equations of Gymnasium's source
code, compared step by step in ``tests/test_aaai2022_delgrange.py``). LunarLander needs the Box2D
engine and is not reproduced. The original controllers (DQN, SAC) and the learned maps are kept in
``data/aaai2022_delgrange.npz``.

    python reproductions/aaai2022_delgrange.py                       # check the stored maps
    python reproductions/aaai2022_delgrange.py --train KEY REPLAY SEED FOLDER   # train again
    python reproductions/aaai2022_delgrange.py --collect FOLDER      # pack them into the data file

Source: `delgrange2022distillation`, Secs. 3-5, Tables 1 and 2 of the appendix.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ddma.benchmarks.mountain_car import car_step
from ddma.methods import latent_model as lm
from ddma.methods import latent_training as lt
from ddma.methods.neural_network import NeuralNetwork

DATA = Path(__file__).resolve().parent / "data" / "aaai2022_delgrange.npz"
GAMMA = 0.99  # not printed in the source; the value of its successor's tables (2023)
CONFIDENCE = 0.95


# ------------------------------------------------------------------ the systems


class CartPole:
    """``CartPole-v0``: 200 steps, reward 1 per step, scaled to 1/2. Labels: cart position
    below 1.5, pole angle below 0.15 (one-sided, as printed)."""

    n_actions, n_u, n_labels, time_limit = 2, 0, 2, 200
    gym_return = staticmethod(lambda r, n: 2 * r)

    def reset(self, k, rng):
        return rng.uniform(-0.05, 0.05, (k, 4))

    def step(self, s, a, rng=None):
        x, v, th, w = s.T
        force = np.where(np.asarray(a) == 1, 10.0, -10.0)
        c, si = np.cos(th), np.sin(th)
        temp = (force + 0.05 * w**2 * si) / 1.1
        th_acc = (9.8 * si - c * temp) / (0.5 * (4.0 / 3.0 - 0.1 * c**2 / 1.1))
        x_acc = temp - 0.05 * th_acc * c / 1.1
        s = np.stack([x + 0.02 * v, v + 0.02 * x_acc, th + 0.02 * w, w + 0.02 * th_acc], axis=1)
        over = (np.abs(s[:, 0]) > 2.4) | (np.abs(s[:, 2]) > 12 * 2 * np.pi / 360)
        return s, np.full(len(s), 0.5), over

    def observe(self, s):
        return s

    def labels(self, s):
        return np.stack([s[:, 0] < 1.5, s[:, 2] < 0.15], axis=1)


class MountainCar:
    """``MountainCar-v0``: 200 steps, reward -1 per step, scaled to -1/2."""

    n_actions, n_u, n_labels, time_limit = 3, 0, 3, 200
    gym_return = staticmethod(lambda r, n: 2 * r)

    def reset(self, k, rng):
        return np.stack([rng.uniform(-0.6, -0.4, k), np.zeros(k)], axis=1)

    def step(self, s, a, rng=None):
        p, v = car_step(s[:, 0], s[:, 1], np.asarray(a) - 1.0)
        return np.stack([p, v], axis=1), np.full(len(s), -0.5), (p >= 0.5) & (v >= 0)

    def observe(self, s):
        return s

    def labels(self, s):
        return np.stack([s[:, 0] >= 0.5, s[:, 0] >= -0.5, s[:, 1] >= 0], axis=1)


class Acrobot:
    """``Acrobot-v1``: 500 steps, reward -1 per step until the goal, scaled to -1/2."""

    n_actions, n_u, n_labels, time_limit = 3, 0, 7, 500
    gym_return = staticmethod(lambda r, n: 2 * r)

    def reset(self, k, rng):
        return rng.uniform(-0.1, 0.1, (k, 4))

    @staticmethod
    def _rate(s, a):
        t1, t2, w1, w2 = s
        d1 = 0.25 + 1 + 0.25 + np.cos(t2) + 2.0
        d2 = 0.25 + 0.5 * np.cos(t2) + 1.0
        phi2 = 0.5 * 9.8 * np.cos(t1 + t2 - np.pi / 2)
        phi1 = -0.5 * w2**2 * np.sin(t2) - w2 * w1 * np.sin(t2)
        phi1 = phi1 + 1.5 * 9.8 * np.cos(t1 - np.pi / 2) + phi2
        a2 = (a + d2 / d1 * phi1 - 0.5 * w1**2 * np.sin(t2) - phi2) / (1.25 - d2**2 / d1)
        return np.stack([w1, w2, -(d2 * a2 + phi1) / d1, a2])

    def step(self, s, a, rng=None):
        torque, y, h = np.asarray(a) - 1.0, s.T, 0.2
        k1 = self._rate(y, torque)
        k2 = self._rate(y + h / 2 * k1, torque)
        k3 = self._rate(y + h / 2 * k2, torque)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + self._rate(y + h * k3, torque))
        th = (y[:2] + np.pi) % (2 * np.pi) - np.pi
        w1 = np.clip(y[2], -4 * np.pi, 4 * np.pi)
        w2 = np.clip(y[3], -9 * np.pi, 9 * np.pi)
        over = -np.cos(th[0]) - np.cos(th[0] + th[1]) > 1.0
        return np.stack([*th, w1, w2], axis=1), np.where(over, 0.0, -0.5), over

    def observe(self, s):
        c, d = np.cos(s[:, :2]), np.sin(s[:, :2])
        return np.stack([c[:, 0], d[:, 0], c[:, 1], d[:, 1], s[:, 2], s[:, 3]], axis=1)

    def labels(self, s):
        y = self.observe(s)
        goal = -np.cos(s[:, 0]) - np.cos(s[:, 0] + s[:, 1]) > 1.0
        return np.hstack([goal[:, None], y >= 0])


class Pendulum:
    """``Pendulum-v1``: 200 steps, cost at most 16.2736, reward scaled to [-1/2, 1/2]."""

    n_actions, n_u, n_labels, time_limit = 0, 1, 4, 200
    WORST = np.pi**2 + 0.1 * 8**2 + 0.001 * 2**2
    gym_return = staticmethod(lambda r, n: (r - 0.5 * n) * Pendulum.WORST)

    def reset(self, k, rng):
        return rng.uniform([-np.pi, -1.0], [np.pi, 1.0], (k, 2))

    def step(self, s, u, rng=None):
        th, w = s.T
        u = np.clip(np.asarray(u, float)[:, 0], -2.0, 2.0)
        angle = (th + np.pi) % (2 * np.pi) - np.pi
        cost = angle**2 + 0.1 * w**2 + 0.001 * u**2
        w = np.clip(w + (15.0 * np.sin(th) + 3.0 * u) * 0.05, -8.0, 8.0)
        return np.stack([th + 0.05 * w, w], axis=1), 0.5 - cost / self.WORST, np.zeros(len(s), bool)

    def observe(self, s):
        return np.stack([np.cos(s[:, 0]), np.sin(s[:, 0]), s[:, 1]], axis=1)

    def labels(self, s):
        y = self.observe(s)
        return np.hstack([y[:, :1] >= np.cos(np.pi / 3), y >= 0])


class PendulumEverywhere(Pendulum):
    """For training only: 50 steps from any angle and speed. The source trains on the pendulum
    itself. It proposes random starts (appendix, "globally-robust RL policy") for training the
    original controller; ddma uses them here for the runs that the small model learns from."""

    time_limit = 50

    def reset(self, k, rng):
        return rng.uniform([-np.pi, -8.0], [np.pi, 8.0], (k, 2))


SYSTEMS = {
    "cartpole": CartPole(),
    "mountaincar": MountainCar(),
    "acrobot": Acrobot(),
    "pendulum": Pendulum(),
}
#: what the training runs on, where it is not the system itself
TRAIN_ON = {"pendulum": PendulumEverywhere()}
#: Table 1 of the source's appendix (temperatures and entropy weight are the defaults), except
#: for the pendulum: rate 1e-4, tau_entropy 7.5e-5 and mix 0.5 there; with them the learned
#: controller did not swing up
OPTIONS = {
    "cartpole": dict(bits=9),
    "mountaincar": dict(bits=10, tau_correction=7.5e-5),
    "acrobot": dict(
        bits=13, slope=0.0, rate=1e-4, tau_entropy=7.5e-5, tau_rate=7.5e-5, priority=0.3, mix=0.5
    ),
    "pendulum": dict(
        bits=13, slope=0.0, rate=1e-3, tau_entropy=2e-5, tau_rate=7.5e-5, priority=0.3,
        latent_actions=3, replay="loss", tau_correction=1e-5,
    ),
}  # fmt: skip


# ------------------------------------------------------------------ original controllers


def original(key, net):
    """The controller from reinforcement learning, observations to inputs. DQN: the input with
    the largest value; SAC: the mean of its random input."""
    if key == "pendulum":
        return lambda y, rng=None: 2.0 * np.tanh(net(np.asarray(y, float)))
    return lambda y, rng=None: np.argmax(net(np.asarray(y, float)), axis=1)


def original_return(key, policy, n, rng):
    """Returns of ``n`` runs of the original controller, in Gym's units."""
    env = SYSTEMS[key]
    x, ids = env.reset(n, rng), np.arange(n)
    total, length = np.zeros(n), np.zeros(n)
    for _ in range(env.time_limit):
        x, r, over = env.step(x, policy(env.observe(x)))
        total[ids] += r
        length[ids] += 1
        x, ids = x[~over], ids[~over]
        if not ids.size:
            break
    return env.gym_return(total, length)


# ------------------------------------------------------------------ stored networks


def _pack(prefix, net):
    out = {f"{prefix}.slope": np.float32(net.slope)}
    for k, (W, b) in enumerate(zip(net.weights, net.biases)):
        out[f"{prefix}.W{k}"], out[f"{prefix}.b{k}"] = W.astype(np.float32), b.astype(np.float32)
    return out


def _unpack(d, prefix):
    n = sum(k.startswith(f"{prefix}.W") for k in d)
    W, b = [d[f"{prefix}.W{k}"] for k in range(n)], [d[f"{prefix}.b{k}"] for k in range(n)]
    return NeuralNetwork(W, b, slope=round(float(d[f"{prefix}.slope"]), 6))


def pack_controller(prefix, c):
    """A learned controller as arrays."""
    out = _pack(f"{prefix}.phi", c.encoder)
    out[f"{prefix}.pi"], out[f"{prefix}.R"] = (
        c.policy.astype(np.float32),
        c.rewards.astype(np.float32),
    )
    if c.inputs is not None:
        out[f"{prefix}.u"] = c.inputs.astype(np.float32)
    return out


def load(key, data=None):
    """``(original controller, learned controller, history)`` of the data file."""
    d = dict(np.load(DATA)) if data is None else data
    pi = d[f"{key}.pi"].astype(float)
    learned = lt.LatentController(
        _unpack(d, f"{key}.phi"), pi / pi.sum(axis=1, keepdims=True), d[f"{key}.R"].astype(float),
        d[f"{key}.u"].astype(float) if f"{key}.u" in d else None,
    )  # fmt: skip
    return original(key, _unpack(d, f"{key}.rl")), learned, json.loads(str(d[f"{key}.history"]))


# ------------------------------------------------------------------ evaluation


def finite_model(controller, runs):
    """The model with the restart as last state, transition frequencies from ``runs``. A latent
    state that ``runs`` never met gets the average of the model's rewards along the runs, so that
    its return (which the bound for rewards uses, as it needs all of them) is an average one."""
    A = controller.policy.shape[1]
    P = lm.estimate_transitions(runs.z, runs.a, runs.z_next, controller.n_codes + 1, A)
    policy = np.vstack([controller.policy, np.eye(A)[0]])
    rewards = np.vstack([controller.rewards, np.zeros(A)])
    average = rewards[runs.z, runs.a].mean()
    rewards[np.setdiff1d(np.arange(controller.n_codes + 1), runs.z)] = average
    return lm.LatentModel(P, policy, rewards)


def cycles_for(env, controller, steps, rng):
    """Runs with about ``steps`` steps; their number is fixed from a first look at the length."""
    mean = run_length(env, controller, rng)
    return lt.run_cycles(env, controller, max(100, int(np.ceil(steps / mean))), rng)


def run_length(env, controller, rng, n=100):
    """Average number of steps of ``n`` runs."""
    return float(lt.run_cycles(env, controller, n, rng).lengths.mean())


def evaluate(key, controller, rng, build=200_000, check=200_000):
    """Model from ``build`` steps (as in the source), one-step errors on ``check`` fresh steps."""
    env = SYSTEMS[key]
    model = finite_model(controller, cycles_for(env, controller, build, rng))
    runs = cycles_for(env, controller, check, rng)
    match = model.probability(runs.z, runs.a, runs.z_next)
    reward = np.abs(runs.reward - model.rewards[runs.z, runs.a])
    H = env.time_limit + 2
    return {
        "model": model,
        "runs": runs,
        "match": match,
        "transition": lm.loss_from_cycles(1 - match, runs.cycle, H, CONFIDENCE),
        "reward": lm.loss_from_cycles(np.minimum(reward, 1.0), runs.cycle, H, CONFIDENCE),
        "return": float(env.gym_return(runs.returns, runs.lengths).mean()),
        "states": int(np.unique(runs.z).size) - 1,
    }


def trusted_steps(match, runs, confidence=CONFIDENCE, limit=0.5):
    """Bounds of :func:`~ddma.methods.latent_model.path_gap` for 1, 2, ... steps from the start,
    as long as they are at most ``limit``. A run that is over goes to the restart, and the
    comparison ends there: both systems then stand still."""
    on, out = runs.z != runs.restart, []
    for N in range(1, 200):
        b = lm.path_gap(
            match[on], runs.cycle[on], confidence, horizon=N, finished=np.unique(runs.cycle)
        )
        if b.value > limit:
            break
        out.append(b.value)
    return out


# ------------------------------------------------------------------ training


def train(key, replay, seed, folder, steps=1_000_000):
    """Train one map; writes ``folder/KEY-REPLAY-SEED.npz``. ``replay``: ``"paper"``, or with one
    change, ``"uniform"`` (plain memory) or ``"marginal"`` (the entropy that the text of the
    source describes; its curves fit the entropy of single states)."""
    Path(folder).mkdir(parents=True, exist_ok=True)
    d = dict(np.load(DATA))
    net = _unpack(d, f"{key}.rl")
    options = {"entropy_of": "states", **OPTIONS[key], "seed": seed, "steps": steps}
    if replay == "uniform":
        options["replay"] = "uniform"
    elif replay == "marginal":
        options["entropy_of"] = "marginal"
    elif replay != "paper":
        raise SystemExit("REPLAY must be paper, uniform or marginal")
    opt = lt.TrainingOptions(**options)
    saved, steps_done = {}, []

    def save(where):
        where.mkdir(parents=True, exist_ok=True)
        path = where / f"{key}-{replay}-{seed}.npz"
        np.savez_compressed(path, history=json.dumps(steps_done), **saved)

    def report(c, t):
        e = evaluate(key, c, np.random.default_rng(t), build=50_000, check=50_000)
        out = {
            "transition": e["transition"].mean,
            "reward": e["reward"].mean,
            "return": e["return"],
            "states": e["states"],
        }
        print(key, replay, seed, t, {k: round(v, 4) for k, v in out.items()}, flush=True)
        saved.update(pack_controller(f"{key}.{t}", c))
        steps_done.append({"steps": t, "report": out})
        save(Path(folder) / "unfinished")  # for a run that is cut off; collect() skips it
        return out

    rec = lt.train_latent_model(
        TRAIN_ON.get(key, SYSTEMS[key]), original(key, net), opt, report=report
    )
    steps_done[:] = rec.history
    save(Path(folder))
    return rec


def choose(history):
    """The stored step of a training run: the smallest transition loss among those whose return is
    within a tenth of the range seen (the source picks "the best trade-off" by hand)."""
    rep = [(h["report"], h["steps"]) for h in history]
    ret = np.array([r["return"] for r, _ in rep])
    good = ret >= ret.max() - 0.1 * (ret.max() - ret.min())
    return min((r["transition"], t) for (r, t), g in zip(rep, good) if g)[1]


def collect(folder):
    """Pack the training runs of ``folder`` into the data file; what they do not replace stays."""
    out, files = dict(np.load(DATA)), sorted(Path(folder).glob("*.npz"))
    if not files:
        raise SystemExit(f"no training runs in {folder}")
    names = [f.stem.rsplit("-", 1)[0] for f in files]
    if len(set(names)) < len(names):
        raise SystemExit("keep one seed per system and replay in the folder")
    for f in files:
        key, replay, _ = f.stem.split("-")
        d = np.load(f)
        history = json.loads(str(d["history"]))
        name = key if replay == "paper" else f"{key}-{replay}"
        for h in history:
            h.update({k: round(v, 5) for k, v in h.pop("report").items()})
        out[f"{name}.history"] = json.dumps(history)
        if replay == "paper":
            t = choose([{"report": h, "steps": h["steps"]} for h in history])
            out[f"{key}.steps"], cut = np.int64(t), f"{key}.{t}."
            out.update({f"{key}.{k[len(cut) :]}": d[k] for k in d.files if k.startswith(cut)})
    np.savez_compressed(DATA, **out)


# ------------------------------------------------------------------ report


#: per system: what is asked, target label, wanted value, steps
QUESTIONS = {
    "cartpole": ("pole angle reaches 0.15 within 100 steps", 1, False, 100),
    "mountaincar": ("goal within 130 steps", 0, True, 130),
    "acrobot": ("goal within 100 steps", 0, True, 100),
    "pendulum": ("angle within 60 degrees of upright within 40 steps", 0, True, 40),
}


def question(key, model, runs):
    """``(text, probability on the model, frequency in the runs)`` of the system's question."""
    text, bit, wanted, N = QUESTIONS[key]
    codes, R = np.arange(model.n_states), model.n_states - 1
    target = (((codes >> bit) & 1) == wanted) & (codes < R)
    value = model.reach(target, codes == R, horizon=N)
    first = model.transitions.row(R * model.n_actions)
    # time of every step within its run, from 0 at the restart
    begin = np.flatnonzero(runs.z == R)
    time = np.arange(runs.z.size) - np.repeat(begin, np.diff(np.r_[begin, runs.z.size]))
    hit = target[runs.z_next] & (time <= N)
    return text, float(first @ value), float(np.unique(runs.cycle[hit]).size / runs.returns.size)


def table(rows, head):
    """Print rows as aligned text."""
    rows = [head, *rows]
    width = [max(len(r[i]) for r in rows) for i in range(len(head))]
    for r in rows:
        print("  " + "  ".join(c.ljust(w) for c, w in zip(r, width)).rstrip())


def main():
    data = dict(np.load(DATA))
    print("One-step errors and returns (200,000 steps to build the model, 200,000 fresh to check)")
    rows, bounds, answers, trust = [], [], [], []
    for key in SYSTEMS:
        policy, learned, _ = load(key, data)
        rng = np.random.default_rng(12345)
        e = evaluate(key, learned, rng)
        rl = original_return(key, policy, 1000, rng).mean()
        LP, LR, model = e["transition"], e["reward"], e["model"]
        rows.append([
            key, f"{learned.n_codes}", f"{e['states']}", f"{LP.mean:.3f}", f"{LP.upper:.3f}",
            f"{LR.mean:.4f}", f"{LR.upper:.4f}", f"{rl:.1f}", f"{e['return']:.1f}",
        ])  # fmt: skip
        raw = GAMMA * LP.upper / (1 - GAMMA)
        ok = lm.reach_gap(LP, GAMMA)
        V = model.returns(GAMMA)
        bounds.append([
            key, f"{raw:.1f}", "yes" if ok.trivial else "no",
            f"{lm.return_gap(LR, LP, GAMMA, V).value:.0f}", f"{1 / (1 - GAMMA):.0f}",
            f"{1 / (1 + LP.upper):.2f}",
        ])  # fmt: skip
        steps = trusted_steps(e["match"], e["runs"])
        trust.append([key, *(f"{v:.2f}" for v in steps[:3]), *["> 0.5"] * (3 - len(steps[:3]))])
        text, on_model, seen = question(key, model, e["runs"])
        answers.append([key, text, f"{on_model:.3f}", f"{seen:.3f}"])
    table(rows, ["system", "words", "used", "L_P", "95% bound", "L_R", "95% bound",
                 "return RL", "return latent"])  # fmt: skip
    print(f"\nBounds in the long run with discount {GAMMA}")
    table(bounds, ["system", "reach (always <= 1)", "says nothing", "rewards", "range",
                   "largest discount with a bound below 1"])  # fmt: skip
    print("\nBounds from the initial states, all properties of the first N steps, confidence 0.95")
    table(trust, ["system", "N=1", "N=2", "N=3"])
    print("\nOne question asked on the model and answered by the fresh runs")
    table(answers, ["system", "question", "model", "runs"])
    print(
        "\nEnd of training: latent states used in the batches, and return of the learned controller"
    )
    rows = []
    for key in SYSTEMS:
        row = [key]
        for name in (key, f"{key}-uniform", f"{key}-marginal"):
            last = json.loads(str(data[f"{name}.history"]))[-1] if f"{name}.history" in data else {}
            row += [f"{last['latent_states']}, {last['return']:.0f}" if last else "-"]
        rows.append(row)
    table(rows, ["system", "as trained above", "plain memory", "entropy over all states"])
    print("\nThe two counterexamples of R-0121")
    P, r, g = np.array([[0.99, 0.01], [0.01, 0.99]]), np.array([0.5, -0.5]), 0.9
    V = np.linalg.solve(np.eye(2) - g * P, r)
    gap = np.abs(V - r / (1 - g)).mean()
    print(f"  rewards: gap {gap:.4f}, printed bound {g * 0.01 * 0.5 / (1 - g) ** 2:.4f}, "
          f"corrected {g * 0.01 * 1.0 / (1 - g) ** 2:.4f}")  # fmt: skip
    T = lm.samples_needed(0.01, 1 - 0.045)
    print(f"  one run: {T} steps, wrong by 1/2 with probability {(1 - 1e-6) ** T:.3f}, "
          "claimed at most 0.045")  # fmt: skip


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train", nargs=4, metavar=("KEY", "REPLAY", "SEED", "FOLDER"))
    ap.add_argument("--collect", metavar="FOLDER")
    args = ap.parse_args()
    if args.train:
        k, r, s, f = args.train
        train(k, r, int(s), f)
    elif args.collect:
        collect(args.collect)
    else:
        main()
