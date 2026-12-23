"""Small random models learned from reinforcement learning controllers with transport costs
(Delgrange, Nowé and Pérez 2023).

The source trains the models of its predecessor (`aaai2022_delgrange.py`) with another loss, on
the same five Gym systems.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_array

from ddma.methods import latent_model as lm
from ddma.methods import latent_transport as lt
from ddma.methods.latent_training import LatentController
from ddma.methods.neural_network import NeuralNetwork

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aaai2022_delgrange as before  # noqa: E402

DATA = Path(__file__).resolve().parent / "data" / "iclr2023_delgrange.npz"
SYSTEMS, GAMMA, CONFIDENCE = before.SYSTEMS, before.GAMMA, before.CONFIDENCE

#: Table 3 of the source's appendix. Temperatures: next state, map to latent states, latent
#: controller, latent action of an input
OPTIONS = {
    "cartpole": dict(bits=9),
    "mountaincar": dict(
        bits=10, activation="relu", hidden=(512, 512), rate=1e-4, critic_rate=1e-4, beta1=0.0,
        weight_transition=25.0, weight_stationary=100.0, critic_updates=20, penalty=10.0,
        temperatures=(1 / 3, 2 / 3, 1 / 3, 1 / 3),
    ),
    "acrobot": dict(
        bits=13, activation="relu", slope=0.2, hidden=(512, 512), rate=2e-4, critic_rate=1e-4,
        beta1=0.0, weight_transition=10.0, weight_stationary=10.0, critic_updates=20,
        penalty=20.0, temperatures=(0.1, 2 / 3, 0.5, 1 / 3),
    ),
    "pendulum": dict(
        bits=13, activation="relu", hidden=(256, 256, 256), rate=3e-4, critic_rate=3e-4,
        latent_actions=3, weight_transition=25.0, weight_stationary=25.0, critic_updates=5,
        penalty=10.0, temperatures=(2 / 3, 2 / 3, 0.5, 1 / 3), mix=0.5,
    ),
}  # fmt: skip


#: settings found in ddma (the pendulum trains on the runs of the predecessor, from any angle and
#: speed), and what differs for single systems
OWN = dict(
    scale=True, activation="relu", slope=0.2, hidden=(128, 128), rate=1e-3, critic_rate=1e-3,
    rate_end=1e-5, weight_transition=50.0, weight_stationary=50.0, critic_updates=2, mix=0.0,
)  # fmt: skip
OWN_FOR = {
    "cartpole": dict(weight_transition=25.0, weight_stationary=100.0, critic_updates=5),
    "pendulum": dict(
        weight_transition=25.0, steps_per_update=4, temperatures=(0.333, 0.333, 0.5, 0.333)
    ),
}  # fmt: skip
OWN_BITS = {k: dict(bits=v["bits"], latent_actions=v.get("latent_actions", 0))
            for k, v in OPTIONS.items()}  # fmt: skip


def evaluate(key, controller, transitions, rng, build=200_000, check=200_000):
    """The evaluation of the predecessor (transition frequencies from ``build`` steps, errors on
    ``check`` fresh steps), and on the same fresh steps the error of the learned transitions."""
    e = before.evaluate(key, controller, rng, build, check)
    runs = e["runs"]
    match = transitions.probability(runs.z, runs.a, runs.z_next)
    H = SYSTEMS[key].time_limit + 2
    e["learned"] = lm.loss_from_cycles(1 - np.clip(match, 0, 1), runs.cycle, H, CONFIDENCE)
    return e


def model_of(controller, transitions):
    """The latent model with the learned transitions, the restart as last state; probabilities
    below 1e-7 are left out. It has all latent states: it also visits some that no run saw."""
    A = transitions.n_actions
    policy = np.vstack([controller.policy, np.eye(A)[0]])
    rewards = np.vstack([controller.rewards, np.zeros(A)])
    return lm.LatentModel(transitions.table(prune=1e-7), policy, rewards)


def pack(prefix, controller, transitions):
    """A trained pair as arrays."""
    out = before.pack_controller(prefix, controller)
    out[f"{prefix}.phi.tanh"] = np.bool_(controller.encoder.activation == "tanh")
    T = transitions
    for name, layers in (("W", T.model.W), ("b", T.model.b)):
        for k, layer in enumerate(layers):
            out[f"{prefix}.P.{name}{k}"] = np.concatenate([v.value.ravel() for v in layer])
    net = dict(hidden=[sum(v.value.shape[0] for v in W) for W in T.model.W[:-1]],
               activation=T.model.shape.activation, slope=T.model.shape.slope)  # fmt: skip
    out[f"{prefix}.P.net"] = json.dumps(net)
    out[f"{prefix}.P.bits"], out[f"{prefix}.P.pi"] = T.restart_bits, T.restart_policy
    return out


def load(key, data=None):
    """``(controller, transitions, history)`` of the data file."""
    d = dict(np.load(DATA)) if data is None else data
    pi = d[f"{key}.pi"].astype(float)
    net = before._unpack(d, f"{key}.phi")
    if d[f"{key}.phi.tanh"]:
        net = NeuralNetwork(net.weights, net.biases, activation="tanh")
    c = LatentController(
        net, pi / pi.sum(axis=1, keepdims=True), d[f"{key}.R"].astype(float),
        d[f"{key}.u"].astype(float) if f"{key}.u" in d else None,
    )  # fmt: skip
    history = json.loads(str(d[f"{key}.history"]))
    n, A, o = d[f"{key}.P.bits"].size, pi.shape[1], json.loads(str(d[f"{key}.P.net"]))
    M = lt.BitModel(n, n + A, o["hidden"], o["activation"], o["slope"], np.random.default_rng(0))
    for name, layers in (("W", M.W), ("b", M.b)):
        for k, layer in enumerate(layers):
            flat, at = d[f"{key}.P.{name}{k}"].astype(np.float32), 0
            for v in layer:
                v.value = flat[at : at + v.value.size].reshape(v.value.shape)
                at += v.value.size
            if at != flat.size:
                raise ValueError(f"the stored weights of {key} do not fit the network")
    return c, lt.LearnedTransitions(M, d[f"{key}.P.bits"], d[f"{key}.P.pi"]), history


def train(key, seed, folder, steps=1_000_000, every=50_000, name="paper", **changes):
    """Train one model; writes ``folder/KEY-NAME-SEED.npz``."""
    Path(folder).mkdir(parents=True, exist_ok=True)
    net = before._unpack(dict(np.load(before.DATA)), f"{key}.rl")
    where = Path(folder) / f"{key}-{name}-{seed}.npz"
    saved, done = {}, []
    everywhere = changes.pop("everywhere", False)

    def report(c, T, t):
        e = evaluate(key, c, T, np.random.default_rng(t), 50_000, 50_000)
        out = {
            "transition": e["transition"].mean, "learned": e["learned"].mean,
            "reward": e["reward"].mean, "return": e["return"], "states": e["states"],
        }  # fmt: skip
        print(key, name, seed, t, {k: round(v, 4) for k, v in out.items()}, flush=True)
        saved.update(pack(f"{key}.{t}", c, T))
        done.append({"steps": t, **{k: round(v, 5) for k, v in out.items()}})
        np.savez_compressed(where, history=json.dumps(done), **saved)
        return out

    if name.startswith("own"):
        changes, everywhere = {**OWN, **OWN_FOR.get(key, {}), **changes}, key in before.TRAIN_ON
    opt = lt.TransportOptions(**{**OPTIONS[key], "seed": seed, "steps": steps, **changes})
    env = before.TRAIN_ON[key] if everywhere else SYSTEMS[key]
    rec = lt.train_latent_transport(
        env, before.original(key, net), opt, report=report, report_every=every
    )
    for h in rec.history:
        print({k: round(v, 4) for k, v in h.items() if k != "report"})
    for d, h in zip(done, rec.history):
        d.update({k: round(v, 5) for k, v in h.items() if k != "report"})
    np.savez_compressed(where, history=json.dumps(done), **saved)


def collect(folder):
    """Pack the training runs of ``folder`` into the data file. Runs called ``own`` (settings
    ``OWN``) give the stored models, the step chosen as in the predecessor but by the loss of the
    learned transitions; of the others only the history is kept."""
    files = sorted(Path(folder).glob("*.npz"))
    if not {f"{key}-own-0" for key in SYSTEMS} <= {f.stem for f in files}:
        raise SystemExit(f"{folder} needs the runs KEY-own-0.npz of all systems")
    out = {}
    for f in files:
        key, name, seed = f.stem.split("-")
        d = np.load(f)
        history = json.loads(str(d["history"]))
        if name == "own" and history[-1]["steps"] < 400_000:
            raise SystemExit(f"{f} is not finished")
        if name == "own" and seed == "0":
            out[f"{key}.history"] = json.dumps(history)
            t = before.choose(
                [
                    {"report": {**h, "transition": h["learned"]}, "steps": h["steps"]}
                    for h in history
                ]
            )
            out[f"{key}.steps"], cut = np.int64(t), f"{key}.{t}."
            out.update({f"{key}.{k[len(cut) :]}": d[k] for k in d.files if k.startswith(cut)})
        else:
            out[f"{key}-{name}-{seed}.history"] = json.dumps(history)
    for k, v in out.items():
        if isinstance(v, np.ndarray) and v.dtype.kind == "f":
            out[k] = v.astype(np.float32)
    np.savez_compressed(DATA, **out)


# ------------------------------------------------------------------ Table 1


def failure(key, z, n_codes):
    """``(stop, bad)`` for the source's failure of a run, by latent state. A run fails when it
    meets a state of ``stop`` with ``bad`` (CartPole: position or angle over the limit), or ends
    in a state of ``bad`` without having met ``stop`` (MountainCar, Acrobot: not at the goal;
    Pendulum: not near upright at the end). The labels are those of the predecessor: for CartPole
    they say "within the limit", those of the source's Table 4 the opposite. For the Pendulum the
    source's formula also counts the ends of later runs, with their small discount; ddma looks at
    one run."""
    z = np.asarray(z)
    bit = lambda i: ((z >> i) & 1).astype(bool) & (z < n_codes)  # noqa: E731
    inside = z < n_codes
    if key == "cartpole":
        unsafe = inside & ~(bit(0) & bit(1))
        return unsafe, unsafe
    if key == "pendulum":
        return np.zeros(z.shape, bool), inside & ~bit(0)
    return bit(0), inside & ~bit(0)


def values_on_model(key, model, steps=1500):
    """``(return, failure probability)`` of one run with discount ``GAMMA``, computed on the
    model from the initial states, until the restart."""
    R = model.n_states - 1
    ptr, to, p = model.chain().table()
    P = csr_array((p, to, ptr), (R + 1, R + 1))
    every = np.arange(R + 1)
    stop, bad = failure(key, every, R)
    r = (model.policy * model.rewards).sum(axis=1)
    r[R] = 0
    ends = P @ (every == R).astype(float)
    hit = (stop & bad).astype(float)
    gain = np.where(stop, 0.0, GAMMA * ends * bad) if key != "cartpole" else np.zeros(R + 1)
    V, F = np.zeros(R + 1), hit.copy()
    for _ in range(steps):
        V = r + GAMMA * (P @ V)
        V[R] = 0
        F = np.where(stop, hit, gain + GAMMA * (P @ F))
        F[R] = 0
    first = lambda v: float((P @ v)[R])  # noqa: E731
    return first(V), first(F)


def values_in_runs(key, runs):
    """The same two numbers, averaged over the runs."""
    R = runs.restart
    begin = np.flatnonzero(runs.z == R)
    time = np.arange(runs.z.size) - np.repeat(begin, np.diff(np.r_[begin, runs.z.size])) - 1
    n = runs.returns.size
    V = np.bincount(runs.cycle, weights=runs.reward * GAMMA ** np.maximum(time, 0))
    stop, bad = failure(key, runs.z, R)
    met = np.full(n, np.inf)
    at = np.flatnonzero(stop)
    np.minimum.at(met, runs.cycle[at], time[at])
    if key == "cartpole":
        F = np.where(np.isfinite(met), GAMMA ** np.where(np.isfinite(met), met, 0), 0)
    else:
        last = np.flatnonzero(runs.z_next == R)
        F = np.zeros(n)
        F[runs.cycle[last]] = GAMMA ** (time[last] + 1) * bad[last]
        F[np.isfinite(met)] = 0
    return float(V.mean()), float(F.mean())


#: Table 1 of the source: L_R, L_P, difference of the returns, failure probability
PRINTED = {
    "cartpole": (0.00499653, 0.399636, 3.71213, 0.0316655),
    "mountaincar": (0.0141763, 0.382323, 2.83714, 0.0),
    "acrobot": (0.0347698, 0.649478, 2.22006, 0.0021911),
    "pendulum": (0.0266745, 0.539508, 4.33006, 0.0348492),
}


def main():
    data = dict(np.load(DATA))
    losses, bounds, values, answers = [], [], [], []
    for key in SYSTEMS:
        c, T, _ = load(key, data)
        rng = np.random.default_rng(12345)
        e = evaluate(key, c, T, rng)
        runs, env = e["runs"], SYSTEMS[key]
        policy = before.original(key, before._unpack(dict(np.load(before.DATA)), f"{key}.rl"))
        rl = before.original_return(key, policy, 1000, rng).mean()
        P, L, LR, p = e["transition"], e["learned"], e["reward"], PRINTED[key]
        losses.append([
            key, f"{int(data[f'{key}.steps'])}", f"{2 * c.n_codes}", f"{e['states']}",
            f"{L.mean:.3f}", f"{L.upper:.3f}", f"{P.mean:.3f}", f"{P.upper:.3f}", f"{p[1]:.3f}",
            f"{LR.mean:.4f}", f"{p[0]:.4f}", f"{rl:.1f}", f"{e['return']:.1f}",
        ])  # fmt: skip
        bounds.append([
            key, f"{GAMMA * L.upper / (1 - GAMMA):.1f}", f"{GAMMA * p[1] / (1 - GAMMA):.1f}",
            f"{1 / (1 + L.upper):.2f}",
        ])  # fmt: skip
        learned = model_of(c, T)
        V, F = values_in_runs(key, runs)
        Vl, Fl = values_on_model(key, learned)
        Vf, Ff = values_on_model(key, e["model"])
        values.append([
            key, f"{V:.2f}", f"{Vl:.2f}", f"{Vf:.2f}", f"{abs(V - Vl):.2f}", f"{abs(V - Vf):.2f}",
            f"{p[2]:.2f}", f"{F:.4f}", f"{Fl:.4f}", f"{Ff:.4f}", f"{p[3]:.4f}",
        ])  # fmt: skip
        text, a, seen = before.question(key, learned, runs)
        b = before.question(key, e["model"], runs)[1]
        answers.append([key, text, f"{a:.3f}", f"{b:.3f}", f"{seen:.3f}"])
        assert env.n_labels + 1 < T.model.n
    print("One-step errors and returns (200,000 steps for the frequencies, 200,000 fresh to check)")
    before.table(losses, [
        "system", "step", "words", "used", "L_P learned", "95%", "L_P frequencies", "95%",
        "source", "L_R", "source", "return RL", "return latent",
    ])  # fmt: skip
    print(f"\nBounds in the long run with discount {GAMMA}, for a probability")
    before.table(bounds, ["system", "ddma", "source's L_P", "largest discount with a bound < 1"])
    print(f"\nOne run with discount {GAMMA}: return and probability to fail")
    before.table(values, [
        "system", "return", "learned", "frequencies", "gap", "gap", "source's gap", "failure",
        "learned", "frequencies", "source's model",
    ])  # fmt: skip
    print("\nOne question asked on the models and answered by the fresh runs")
    before.table(answers, ["system", "question", "learned", "frequencies", "runs"])
    print("\nEnd of every training run: return, latent states used, L_P learned and frequencies")
    rows = []
    for name in sorted(k[: -len(".history")] for k in data if k.endswith(".history")):
        h = json.loads(str(data[f"{name}.history"]))
        z = h[-1]
        rows.append([
            name, f"{z['steps']}", f"{z['return']:.1f}", f"{z['states']}",
            f"{z['learned']:.3f}", f"{z['transition']:.3f}",
        ])  # fmt: skip
    before.table(rows, ["run", "steps", "return", "used", "learned", "frequencies"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train", nargs=3, metavar=("KEY", "SEED", "FOLDER"))
    ap.add_argument("--change", default="{}", help="other settings, as JSON")
    ap.add_argument("--collect", metavar="FOLDER")
    args = ap.parse_args()
    if args.train:
        k, s, f = args.train
        train(k, int(s), f, **json.loads(args.change))
    elif args.collect:
        collect(args.collect)
    else:
        main()
