# Small random models learned with transport costs (Delgrange, Nowé and Pérez 2023)

**Source:** `delgrange2023wasserstein` (Delgrange, Nowé and Pérez, "Wasserstein auto-encoded MDPs: formal verification of efficiently
distilled RL policies with many-sided guarantees", ICLR 2023), read in arXiv 2303.12558v2 on 2026-12-23. The authors' code was not read.
Theory register: [R-0131](../theory/R-0131.md) (the training), [R-0121](../theory/R-0121.md) (the checks).
**Code:** {mod}`ddma.methods.latent_transport` (the learning), {mod}`ddma.methods.latent_model` (the model and the checks, shared with the
method of 2022); reproduction `reproductions/iclr2023_delgrange.py`; tests `tests/test_latent_transport.py`, `tests/test_iclr2023_delgrange.py`.

Wave 8 of the abstraction-methods plan, roadmap M2.36. It answers the same question as its predecessor
[Delgrange, Nowé and Pérez 2022](delgrange2022distillation.md): replace a given controller by one on a few thousand states, together with a
finite random model of the closed loop.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because the method neither finds a controller for a goal nor proves one correct from given states:
  it approximates a controller that is given, and its bounds are averages over states.

## What is new against 2022

The guarantees are the same, the training is another one. The loss adds up three distances: between a step of the system and what a decoder makes of
its latent version, between the next latent state of the system and that of the model, and between the latent steps of the given controller
and those of the learned one. The last two are transport costs, each measured by a second network (a critic). The transition probabilities of the model
are learned too, with bits that depend on each other. The source says that no counting of transitions is needed afterwards.

```python
import numpy as np
from ddma.methods import latent_model as lm, latent_training as lt, latent_transport as tr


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
options = tr.TransportOptions(
    bits=5, steps=20_000, start=1000, hidden=(32, 32), activation="relu", slope=0.2, rate=3e-3,
    critic_rate=3e-3, weight_transition=20, weight_stationary=20, critic_updates=2, scale=True,
)
record = tr.train_latent_transport(env, given, options)
small, learned = record.controller, record.transitions

# the model with the learned transition probabilities; last state: restart
model = lm.LatentModel(learned.table(), np.vstack([small.policy, [1.0, 0.0]]))

fresh = lt.run_cycles(env, small, 2000, rng)  # runs of the learned controller, for the check
match = model.probability(fresh.z, fresh.a, fresh.z_next)
loss = lm.loss_from_cycles(1 - match, fresh.cycle, env.time_limit + 2, confidence=0.95)
lm.reach_gap(loss, discount=0.9).value  # average gap of the discounted probability to reach a set
```

## What the guarantees say, and what they do not

The table on the page of [the method of 2022](delgrange2022distillation.md) holds unchanged, for the learned transition probabilities as for frequencies: the check
only needs runs that were not used to build the model. New are the statements about the training (R-0131):

| Statement | Status |
|---|---|
| The distance between the latent steps of the running system and those of the model is at most the sum of the two transport costs | proven in the source |
| On exact words of bits, the transition cost is at least the average one-step error under the same controller | elementary step of ddma |
| The costs that the critics report bound anything | no: a critic with a gradient penalty can report too much or too little |
| Small costs under the *given* controller say something about the runs of the *learned* one | no: both can be 0 while the one-step error of the learned one is 0.98 (example in R-0131, item 5) |

## What differs from the source

| Source | ddma |
|---|---|
| settings per system (Table 3 of the appendix) | own settings, `OWN` and `OWN_FOR` in the reproduction script, see below; the printed ones are kept there as `OPTIONS` |
| states and inputs in their own units | scaled to spread 1 (`scale`) |
| constant step size; a falling one is called good practice, not necessary (B.8) | falls linearly, to $3.5 \cdot 10^{-5}$ after 400,000 steps |
| pendulum trained on its own runs | on runs of 50 steps from any angle and speed, as for 2022 |
| TensorFlow | NumPy, one core, 10 to 25 minutes for 400,000 steps |
| the restart is a state, left with probability 1/4 per step (B.2); how the learned probabilities are used from there in the verification is not described | in the finished model it is left at once, with the learned probabilities given that it is left |

## Reproduced results

The original controllers are those of the 2022 reproduction (trained in ddma; the source's were not looked for in the authors' repository).
RESULTS

## Known issues

- **The losses of Table 1 are probably not those of the learned model.** The text says that these methods "do not require this additional reconstruction step to obtain losses that can be leveraged to assess the
  quality of the model" (Sec. 4), but for Acrobot and Pendulum the printed $L_P$ (0.649 and 0.540) lie near the curves for *frequencies* in Fig. 4b (about 0.65 and 0.50), not with the curves for the learned
  probabilities (about 0.96 and 0.80, read off the figure). This is an inference from the figure. In ddma, too, the printed differences of the returns can only be approached with frequencies.
- **The steady state $\bar\xi$ is not one.** The text calls it the stationary distribution of the latent model, but its bits, except the labels, are
  fixed as fair and independent (Sec. 3.2). It is stationary only by chance, and the cost can then never be 0 (R-0131).
- **"Posterior collapse is not observed, naturally avoided in WAEs"** (Sec. 4). In ddma it is the steady-state term with its fair bits that prevents
  a collapse. In one run with the weight 10 for this term in place of 100, all states that CartPole visits under the given controller had the same latent state
  (three reports checked; more than 60 latent states with weight 100), and the learned controller fell after 9 steps.
- **Penalised critics overestimate.** For two latent steps that differ in one bit the best critic of the printed setting reports 2.9 times (CartPole) and 6 times
  (MountainCar) the distance (R-0131, item 4).
- **The bounds say nothing at $\gamma = 0.99$:** with the printed losses of Table 1 they are 38 to 64 for a probability on the four systems treated here (13 for LunarLander). A bound below 1
  needs a loss below 0.0101, a bound of 0.1 one of about 0.001. Appendix B.7 says that the guarantees mean that "reachability probabilities in the latent MDP compared to
  those in the original one are close"; at these losses they do not.
- **Confidence.** As in 2022, the steps of one run are counted as independent draws (R-0121).
- **Slips:** MountainCar's label is printed as "position > 1.5" (its positions end at 0.6; the goal is at 0.5) and its number of inputs as 2 (Gym has 3); appendix C gives the entropy of 6 fair
  bits (for the method of 2022) as 4.188, it is $6 \ln 2 = 4.159$; Fig. 6 shows a value difference that rises for MountainCar, where the text says that it decreases.
