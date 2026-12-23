# Small random models learned from a trained controller (Delgrange, Nowé and Pérez 2022)

**Source:** `delgrange2022distillation` (Delgrange, Nowé and Pérez, "Distillation of RL policies with
formal guarantees via variational abstraction of Markov decision processes", AAAI 2022), read in arXiv
2112.09655v2 on 2026-12-23. The version in the proceedings could not be opened. Theory register: [R-0121](../theory/R-0121.md).
**Code:** {mod}`ddma.methods.latent_model` (the model and the checks), {mod}`ddma.methods.latent_training`
(the learning); reproduction `reproductions/aaai2022_delgrange.py`; tests `tests/test_latent_model.py`,
`tests/test_latent_training.py`, `tests/test_aaai2022_delgrange.py`.

Wave 8 of the abstraction-methods plan, roadmap M2.34. The successor of 2023 (`delgrange2023wasserstein`, another way of
training) is not built.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because the method neither finds a controller for a goal nor proves one correct from given states:
  it approximates a controller that is given, and its bounds are averages over states.

## What it answers

A controller, for example a network from reinforcement learning, runs a system whose equations are unknown. Can it be replaced by a
controller on a few thousand states, together with a finite random model of the closed loop on which probabilities can be computed? And
how far are these probabilities from the true ones?

```python
import numpy as np
from ddma.methods import latent_model as lm, latent_training as lt


class Line:  # a point pushed left or right; a run is over outside [-1, 1]
    n_actions, n_u, n_labels, time_limit = 2, 0, 1, 30

    def reset(self, k, rng):
        return rng.uniform(-0.5, 0.5, (k, 1))

    def step(self, x, u, rng):
        x = x + 0.2 * np.where(u == 1, 1, -1)[:, None] + rng.normal(0, 0.02, x.shape)
        return x, -0.5 * np.minimum(np.abs(x[:, 0]), 1), np.abs(x[:, 0]) > 1

    def observe(self, x):
        return x

    def labels(self, x):
        return np.abs(x) > 1


env, rng = Line(), np.random.default_rng(0)
given = lambda y, rng: (y[:, 0] < 0).astype(int)  # the controller to imitate
options = lt.TrainingOptions(bits=4, steps=20_000, start=1000, hidden=(32, 32), rate=3e-3)
small = lt.train_latent_model(env, given, options).controller

build = lt.run_cycles(env, small, 2000, rng)  # runs of the learned controller
P = lm.estimate_transitions(build.z, build.a, build.z_next, small.n_codes + 1, 2)
model = lm.LatentModel(P, np.vstack([small.policy, [1.0, 0.0]]))  # last state: restart

fresh = lt.run_cycles(env, small, 2000, rng)  # new runs, for the check only
match = model.probability(fresh.z, fresh.a, fresh.z_next)
loss = lm.loss_from_cycles(1 - match, fresh.cycle, env.time_limit + 2, confidence=0.95)
lm.reach_gap(loss, discount=0.9).value  # average gap of the discounted probability to reach a set
```

## What the guarantees say, and what they do not

| Statement | Status |
|---|---|
| Long run: the average gap of a discounted probability to reach a set is at most $\gamma L_P / (1 - \gamma)$, with $L_P$ the average one-step error | proven in the source |
| The same number bounds the average distance to the model in the bisimulation pseudometric for labels; a similar one holds for rewards | proven in the source |
| The same for discounted rewards | proven after a correction: the printed constant is too small, by a factor of up to 2 |
| $L_P$ from samples | holds with a confidence level. The source counts the steps of one run, which is not covered by its proof and false in general; ddma counts independent restarts |
| From the initial states, for all properties of the first $N$ steps at once | step of ddma (R-0121, item 6), with a confidence level |
| For one given state | nothing: all bounds are averages |
| For the original controller | nothing: they hold for the learned one |

The training itself proves nothing. If the model is built from runs, the check needs other runs.

## What differs from the source

| Source | ddma |
|---|---|
| constant $K_V$ in the bound for rewards | range of the model's returns (R-0121, item 2) |
| Hoeffding's inequality for the steps of one run | for independent cycles between restarts (item 5); the source's rule stays available for independent draws |
| TensorFlow, 8 cores | NumPy, one core, about 25 minutes for a million steps |
| entropy term: over all states in the text, of single states in the figure | both (`entropy_of`), as the sum over the learned bits in a batch; the results below use the entropy of single states, which fits the figures |
| pendulum trained on its own runs, learning rate $10^{-4}$ | trained on runs of 50 steps from any angle and speed, learning rate $10^{-3}$, entropy weight falling more slowly ($2 \cdot 10^{-5}$ for $7.5 \cdot 10^{-5}$), no mixing with the learned controller |
| spread of the decoders free | at least 0.05, states and inputs scaled to spread 1 |
| memory with exact priorities | priorities up to 50 updates old |
| restart: not described | a state of its own, reached after each run |

@@RESULTS@@

## Known issues

- **The constant $K_V$ (Lemma B.3, used in Lemma B.4 and Thm. 3.5).** Its first branch $R_{\max}/(1-\gamma)$ fails on a system with two states: average gap 0.763, printed
  bound 0.45. The confusion of two versions of the total variation distance comes from `gelada2019deepmdp`. Bounds for reaching a set are not affected.
- **The number of steps in Lemma 3.4 and Thm. 3.5** is right for independent draws. For one run there is a chain with two states where the
  estimate is wrong by $\frac12$ with probability 0.978 while the lemma allows 0.045.
- **"These values are thus guaranteed to upper bound ... their value difference"** (Sec. 5, on losses of 0.2 to 0.6). The bound is the loss times
  $\gamma/(1-\gamma)$, which for $\gamma = 0.99$ is 20 to 60, for a probability.
- **Bounds for two single states with the same latent state** divide by the long-run probability of a state, which is 0 for continuous states.
  The authors use another argument in a later paper (arXiv 2510.12312).
- **The remark that $L_P$, unlike the sampled loss, is not sensitive to the entropy of $\bar P$** (Sec. 5). For deterministic systems the sampled loss *is* $L_P$ (R-0121, item 3).

@@NOTREP@@
