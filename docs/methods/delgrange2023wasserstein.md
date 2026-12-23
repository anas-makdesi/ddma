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
    bits=5,
    steps=20_000,
    start=1000,
    hidden=(32, 32),
    activation="relu",
    slope=0.2,
    rate=3e-3,
    critic_rate=3e-3,
    weight_transition=20,
    weight_stationary=20,
    critic_updates=2,
    scale=True,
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
| step sizes of Table 3, no schedule given; a falling one is called good practice, not necessary (B.8) | falls linearly, to $3.5 \cdot 10^{-5}$ after 400,000 steps |
| pendulum trained on its own runs | on runs of 50 steps from any angle and speed, as for 2022 |
| TensorFlow | NumPy, one core, about 4 to 40 minutes for 400,000 steps |
| the restart is a state, left with probability 1/4 per step (B.2, B.8); how the learned probabilities are used from there in the verification is not described | in the finished model it is left at once, with the learned probabilities given that it is left |

## Reproduced results

The original controllers are those of the 2022 reproduction (trained in ddma; the source's were not looked for in the authors' repository).
One training run of 400,000 steps per system, seed 0, with settings found in ddma. The stored model is the best report: the smallest loss of the learned
probabilities among the reports whose return is close to the best one. Losses are measured on 200,000 fresh steps, frequencies counted on 200,000 others. "Learned" is the model with
the learned transition probabilities, "counted" the one with frequencies on the same latent states.

| System (step) | words, used | $L_P$ learned | $L_P$ counted | $L_P$ source | $L_R$ (source) | return: given, learned controller | 2022 method: return, $L_P$ counted |
|---|---|---|---|---|---|---|---|
| CartPole (250,000) | 512, 65 | 0.738 | 0.666 | 0.400 | 0.005 (0.005) | 200, 200 | 183, 0.591 |
| MountainCar (200,000) | 1024, 70 | 0.318 | 0.360 | 0.382 | 0.002 (0.014) | -124, -119 | -124, 0.294 |
| Acrobot (200,000) | 8192, 674 | 0.787 | 0.690 | 0.649 | 0.007 (0.035) | -102, -88 | -98, 0.600 |
| Pendulum (300,000) | 8192, 248 | 0.582 | 0.459 | 0.540 | 0.032 (0.027) | -149, -399 | -166, 0.432 |

What the models say, against the runs of the learned controller (discount 0.99 and one run in the first three columns; the source gives the difference of the returns for its own controllers):

| System | discounted return: runs, learned, counted | difference in the source | probability to fail: runs, learned, counted | question | answer: runs, learned, counted |
|---|---|---|---|---|---|
| CartPole | 43.3, 29.1, 34.2 | 3.7 | 0.001, 0.742, 0.001 | pole reaches 0.15 within 100 steps | 0.000, 0.588, 0.001 |
| MountainCar | -34.9, -49.2, -34.1 | 2.8 | 0.000, 0.012, 0.000 | goal within 130 steps | 1.000, 0.006, 0.692 |
| Acrobot | -28.9, -32.4, -24.7 | 2.2 | 0.000, 0.211, 0.000 | goal within 100 steps | 0.849, 0.214, 0.678 |
| Pendulum | 30.1, 19.4, 24.3 | 4.3 | 0.019, 0.006, 0.049 | within 60 degrees of upright in 40 steps | 0.897, 0.991, 0.914 |

ddma stops at the end of the run. The source's formulas for the return, and for the Pendulum's failure, can also be read as going on through later runs, so these columns compare only roughly.

- **Claim that holds for CartPole and MountainCar, with ddma's settings: faster learning.** CartPole reaches 200 and MountainCar -122 or better at the first report, after 50,000 steps. With the method of 2022 CartPole jumped above 160 only after about 300,000 steps. A second
  run each with other random draws gives the same picture (CartPole 196 to 200 in all reports, MountainCar -119 to -130). In the first run MountainCar varies between -119 and -148 later (-141 at the end). For Acrobot the difference to 2022 is small, the Pendulum is not better.
- **Claim that does not hold in ddma: a good model without counting.** The learned probabilities answer questions badly, although their losses look like the counted ones. For MountainCar the learned model has the smaller loss (0.318 against 0.360),
  but says that the goal is reached within 130 steps in 0.6 % of the runs instead of all. The step into the goal happens once per run, that is in 1 of 120 steps, and the learned model gives each of these steps a probability below 0.00002. The average loss
  hardly sees this. Count the transitions ({func}`~ddma.methods.latent_model.estimate_transitions`) before asking such questions.
- **Pendulum: only in part.** The learned controller swings up, but its return is -399 against -149 of the given one, and -166 with the method of 2022. More than ten settings were tried, all but two of them stopped early; at their last reports most were between -550 and -1100. The stored one was chosen by its return.
- **Printed settings.** With Table 3 and unscaled states the learned controller of CartPole stays between 56 and 140 of 200 for 400,000 steps, and $L_P$ of the learned probabilities at 0.96 to 1.00. Scaling the states to spread 1 alone brings 200 from the first report, with $L_P$ still at 0.95 to 0.99 (a run of 200,000 steps). The other settings of `OWN` together bring it down;
  which of them matter was not tested. Several settings were tried for CartPole too: with earlier ones the return fell again, to between 30 and 111, after a good start.
- **What the bounds say.** At $\gamma = 0.99$ the long-run bounds are 36 to 92 for a probability. They are below 1 only for discounts up to 0.52 to 0.73.

## Known issues

- **The losses of Table 1 are probably not those of the learned model.** The text says that these methods "do not require this additional reconstruction step to obtain losses that can be leveraged to assess the
  quality of the model" (Sec. 4), but for Acrobot and Pendulum the printed $L_P$ (0.649 and 0.540) lie near the curves for *frequencies* in Fig. 4b (about 0.65 and 0.50), not with the curves for the learned
  probabilities (about 0.96 and 0.80, read off the figure). This is an inference from the figure.
- **The steady state $\bar\xi$ is not one.** The text calls it the stationary distribution of the latent model, but its bits, except the labels, are
  fixed as fair and independent (Sec. 3.2). It is stationary only by chance, and the cost can then never be 0 (R-0131).
- **"Posterior collapse is not observed, naturally avoided in WAEs"** (Sec. 4). In ddma it is the steady-state term with its fair bits that seems to prevent
  a collapse. In two runs with the weight 10 for this term in place of 100 (other settings differed), more than 99.9 % of the states that CartPole visits under the given controller had the same latent state
  (all reports of one run checked; more than 60 latent states in use with weight 100), and the learned controller fell after 9 steps.
- **Penalised critics overestimate.** For two latent steps that differ in one bit the best critic of the printed setting reports 2.9 times (CartPole) and 6 times
  (MountainCar) the distance (R-0131, item 4).
- **The bounds say nothing at $\gamma = 0.99$:** with the printed losses of Table 1 they are 38 to 64 for a probability on the four systems treated here (13 for LunarLander). A bound below 1
  needs a loss below 0.0101, a bound of 0.1 one of about 0.001. Appendix B.7 says that the guarantees mean that "reachability probabilities in the latent MDP compared to
  those in the original one are close"; at these losses they do not.
- **Confidence.** As in 2022, the steps of one run are counted as independent draws (R-0121).
- **Slips:** MountainCar's label is printed as "position > 1.5" (its positions end at 0.6; the goal is at 0.5) and its number of inputs as 2 (Gym has 3); appendix C gives the entropy of 6 fair
  bits (for the method of 2022) as 4.188, it is $6 \ln 2 = 4.159$; Fig. 6 shows a value difference that rises for MountainCar, where the text says that it decreases.

## Not reproduced

LunarLander (needs the simulator Box2D), the Pendulum's good return, the small losses and return differences of Table 1 for CartPole, a useful model from the learned probabilities alone, the exact curves of the figures (the original controllers used here are ddma's own), and training with the
printed settings. Listed in `docs/REPRODUCTION.md`.
