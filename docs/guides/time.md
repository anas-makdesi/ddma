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
| `exact` | the flow over one period (closed form, matrix exponential) | at the sampling instants |
| `numerical` | an integrator's approximation of that flow (error not bounded) | at the sampling instants, up to the unbounded integration error |
| `approximation` | a discretisation taken as the system (one Euler step) | nowhere: the claim is about the discretised model only |

The schemes form an open registry ({func}`~ddma.core.register_link_scheme`). The record also
says that the input is held constant over a period (zero-order hold) and whether the
disturbance is held constant (`"constant"`, ddma's samplers) or may vary within the period
(`"varying"`, the sampled system of `reissig2017feedback`, Def. VIII.1, eq. (22)). The link
does not take part in equality, hashing, `repr` or `to_dict` of the time domain, so chaining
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
| `sampling_instants` | discrete time linked to a continuous-time system by an `exact` or `numerical` scheme | at sampling instants (tau = ...) |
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
  `specification_satisfied (deterministic) at sampling instants (tau = 0.3)`.

What a method is (sampled, continuous to continuous, discrete time) is never stored on the
method: it follows from the system it is given. The same grid method gives "at every step"
on a discrete-time model and "at sampling instants" on the sampled vehicle.

## Between samples

`TimeScope.between_samples` is a slot for a guarantee that the claim also holds between the
instants. Published arguments (read at the source, 11 Dec 2026):

- a bound $\lVert f(x, u, w) \rVert \le M$ on the safe set: every time lies within
  $\tau/2$ of an instant, so the state is within $M\tau/2$ of a sampled state, and a
  specification strengthened by that margin holds in continuous time (`liu2021closing`,
  Prop. 3; `fainekos2007robust`, Thm. 1 and Cor. 1);
- a reach tube over $[k\tau, (k+1)\tau]$ (`tabuada2009verification`, Sec. 10.2 with
  Prop. 7.31 for linear systems; `li2015computing`, Def. 1 and Thm. 1, for local tubes);
- the general frame: perturbation maps on the outputs give a robust specification whose
  sampled satisfaction carries over to continuous time (`reissig2017feedback`, Sec. VI-B,
  Thm. VI.4).

Today only the CORA and JuliaReach tube entries check the time between samples (metric
`proved_safe_dense_time`). No method fills the slot yet; a check by the speed margin is the
next step and will be an optional variant, so existing results do not change.
