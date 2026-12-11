# Time: sampling instants and between samples

Core change 5 of the wave-6 architecture review: a guarantee says where in time it holds.
A result about the time-$\tau$ sampled system of a continuous-time system holds for the
continuous-time system **at the sampling instants** $t = k\tau$ only; ddma now states this in
the record instead of a note. Design document (11 Dec 2026, thread "State sampled guarantees
at sampling instants"): "Sampled guarantees: at sampling instants and between samples". The
record design is ddma's own (no published source).

## The sampling link

A discrete-time time domain {class}`~ddma.core.DiscreteTime` may carry a
{class}`~ddma.core.SampledFrom` record: how the discrete-time system was made from a
continuous-time one.

| scheme | the step is | a guarantee on it holds for the continuous-time system |
|---|---|---|
| `exact` | the flow over one period (closed form, matrix exponential) | at the sampling instants (for disturbances held constant over each period, when the link says so) |
| `numerical` | an integrator's approximation of that flow (error not bounded) | at the sampling instants for the integrated model only: no bound links it to the true flow, and the description says so |
| `approximation` | a discretisation taken as the system (one Euler step) | nowhere: the claim is about the discretised model only |

The schemes form an open registry ({func}`~ddma.core.register_link_scheme`). The record also
says that the input is held constant over a period (zero-order hold) and whether the
disturbance is held constant (`"constant"`, ddma's samplers) or may vary within the period
(`"varying"`, the sampled system of `reissig2017feedback`, Def. VIII.1, eq. (22)). The link
decides what the claim covers: with a constant disturbance, an exact step is only part of
Reissig's sampled system (the disturbances constant on each period). It does not take part in equality, hashing, `repr` or `to_dict` of the time domain, so chaining
two steps, stored run keys and the MATLAB parity references are unchanged.

Who records it: {meth}`ddma.core.ContinuousTimeSystem.discretize` (scheme `numerical`, the
Runge-Kutta steps), the exact zero-order-hold sampler of the ARCH linear entries (`exact`),
the comparison harness for every continuous-time entry it samples (the scheme given to
{func}`ddma.comparison.register_sampler`; `exact` for the vehicle maze and network entries,
`numerical` otherwise), and the four Euler entries (`lorenz_tac`,
`lotka_volterra_2d_euler`, `acc_force_ifac`, `unicycle_mpc_online`: `approximation`).

## The time scope

{func}`ddma.core.time_scope` reads the scope off a system or time domain
({class}`~ddma.core.TimeScope`, kinds from an open registry):

| kind | when | description |
|---|---|---|
| `all_times` | continuous time | at all times |
| `sampling_instants` | discrete time linked to a continuous-time system by an `exact` or `numerical` scheme | at sampling instants (tau = ...; with the link's qualifiers: numerically integrated model, disturbance held constant over each period) |
| `steps` | discrete time with no link, or an `approximation` link | at every step (of the discretised model, not of the continuous-time system) |
| `none` | a static map | no time |

Where it appears:

- {attr}`ddma.core.Abstraction.time_scope`: the scope set on the first guarantee, else the
  scope of the concrete system. `describe()` prints it; `to_dict()` adds it when it is
  stated on the guarantee or is "at sampling instants".
- {class}`ddma.core.Guarantee` has an optional `time_scope` (for results with no abstraction
  record); `describe()` and `to_dict()` give it when set.
- The comparison harness fills `GuaranteeSummary.time_scope` (a sentence) for every run on
  an entry linked to a continuous-time system, so result tables read, for example,
  `specification_satisfied (deterministic) at sampling instants (tau = 0.3; disturbance held
  constant over each period)`.

What a method is (sampled, continuous to continuous, discrete time) is never stored on the
method: it follows from the system it is given. The same grid method gives "at every step"
on a discrete-time model and "at sampling instants" on the sampled vehicle.

## Between samples

`TimeScope.between_samples` is a slot for a guarantee that the claim also holds between the
instants. Published arguments (read at the source, 11 Dec 2026):

- **A speed bound** (`liu2021closing`, Prop. 3, Sec. 3.2, proof in App. F). With
  $\lVert f(x, u) \rVert_\infty \le M$ on the domain $X$ and an additive disturbance of
  size at most $\delta$, every time $t$ lies within $\tau/2$ of an instant $i\tau$, so
  $\lVert x(t) - x(i\tau) \rVert_\infty \le (M + \delta)\tau/2$, and a specification
  strengthened by $\varepsilon \ge (M + \delta)\tau/2$ (in the same norm) on the sampled
  path holds in continuous time. Conditions to keep when ddma uses it: the bound must hold
  wherever the trajectory can be between two instants (Liu takes the whole domain $X$ and
  trajectories that stay in it; a bound on the safe set alone needs a first-exit argument);
  times after the last checked instant are not covered; the strengthening uses the norm of
  the bound.
- **A bound on how fast a signal changes** (`fainekos2007robust`, Thm. 1, Cor. 1,
  Assumptions 1-3). If $d(s(t), s(t')) \le E(\lvert t - t' \rvert)$ and the samples are at
  most $\Delta\tau$ apart, a sampled signal that satisfies the strengthened formula
  $H(\varphi)$ with robustness above $E(\Delta\tau)$ satisfies $\varphi$ in continuous time
  ($\Delta\tau$ below a third of the shortest time window of the formula, bounded time).
  The margin is $E(\Delta\tau)$, for example $L\,\Delta\tau$, not half of it.
- **A reach tube over the period**. For autonomous linear systems $\dot x = Ax$ the tube
  $R_{[0,\tau]}(Z)$ of a zonotope $Z$ is enclosed by an inflated zonotope
  (`tabuada2009verification`, Prop. 7.31), which Sec. 10.3 (p. 161) proposes for the
  inter-sample question; `li2015computing` (Def. 1, Thm. 1) builds abstractions whose
  conditions use local tubes over each transition's duration (chosen per cell and input).
- **The general frame** (`reissig2017feedback`, Sec. VI-B, the remark before Thm. VI.4,
  pointing to Fainekos, Girard, Kress-Gazit and Pappas 2009): perturbation maps on the
  outputs give a robust specification, so that properties of the sampled behaviour carry
  over to continuous time. Thm. VI.4 itself is about the sampled closed loop.

Today only the CORA and JuliaReach tube entries check the time between samples (metric
`proved_safe_dense_time`). No method fills the slot yet; a check by the speed margin is the
next step and will be an optional variant, so existing results do not change.
