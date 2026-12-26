# Switches that come late (Kido, Sedwards and Hasuo 2018)

**Sources:** `kido2018bounding` (Kido, Sedwards and Hasuo, "Bounding errors due to switching delays in incrementally stable switched systems", ADHS 2018; read in full as arXiv:1712.06311v2) and, for controllers that read the state, `kader2018symbolic` (Kader, Girard and Saoud, ADHS 2018), Thm. 2.
Theory register: [R-0292](../theory/R-0292.md). **Code:** {mod}`ddma.methods.late_switches`; comparison recipe `ddma.methods.late_switches_recipe`; reproduction `reproductions/adhs2018_kido.py`; tests `tests/test_late_switches.py`. Roadmap M2.76.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.late_switches.safety`).

## What it does

A controller chooses a mode every $\tau$ seconds, for example "switch closed" or "switch open" of a voltage converter. The command travels through a network, so the plant changes its mode up to $\delta_0$ seconds late. The lattice model of {doc}`girard2010approximately` assumes that it changes at once. How much larger must its precision be?

If every mode forgets its initial state, the error of one late switch fades before the next one. Three numbers decide: how far one late switch pushes the state away, how fast errors fade, and how often switches come.

| compared | error of one late switch | fades by | reads the state |
|---|---|---|---|
| both systems at the same time, same sequence of modes ({func}`~ddma.methods.late_switches.late_switch_error`, the source) | $\nu\delta_0$ | $\mu e^{-\kappa(\tau - \delta_0)}$ | never |
| lattice model and plant at $k\tau$ (`compare="same_time"`) | $\frac\nu\kappa (e^{\kappa\delta_0} - 1) e^{-\kappa\tau}$ | $e^{-\kappa\tau}$ | at $k\tau$ |
| lattice model at $k\tau$, plant at its own $k$-th switch (`compare="by_event"`) | $\delta_0 \sup\Vert f_p\Vert$ | $e^{-\kappa(\tau - \delta_0)}$ | at the switch |

$\nu$ is the difference in speed of two modes, $\kappa$ the decay rate, $\mu$ the price of changing from the function of one mode to that of another. The total error is the error of one switch divided by one minus the fading.

```python
from ddma.benchmarks.dcdc_boost import A1, A2, B
from ddma.core import Box
from ddma.methods.late_switches import build_late_switch_model
from ddma.methods.switched_symbolic import switched_certificate, switched_safety_controller

modes = [(A1, B), (A2, B)]  # dx/dt = A x + b
c = switched_certificate([A1, A2], P=[[1.0224, 0.0084], [0.0084, 1.0031]])
safe = Box([1.3, 5.7], [1.7, 5.8])
model = build_late_switch_model(modes, safe, 0.5, 5e-5, eta=1e-4, certificate=c)
print(round(model.eps, 4), round(model.eps_delay, 4))  # 0.0174 0.0029
controller = switched_safety_controller(model, safe)  # for the converter with late switches
```

With `"by_event"` the relation also compares the clocks: the plant is at most $\delta_0$ late at every switch, however long it runs. Then goals with deadlines carry over ({func}`ddma.core.carry_over`): "in the target within 5 s" becomes "within $5 - \delta_0$ seconds" for the model.

## What is wrong in the source

- **The controller of Sec. 7 does not exist.** It should keep the converter without delay in the safe set shrunk by $\varepsilon_1 = 0.0294$ on every side. No state allows this. The set is 0.1 high, 0.0412 after shrinking, and one period with the switch closed already lowers the voltage coordinate by 0.0404. Rem. 7.1 of the source calls the shrinking "conservative". A controller exists for a delay of 0.0002 instead of 0.0005, or for a larger safe set.
- **Water tank (App. B).** The constant $\mu = 1.633$ is too small, $V_{ON} \le \mu V_{OFF}$ needs 1.8022. The error bound is 0.890, not 0.748. The largest error in simulated runs is 0.147, so the printed number is not shown to be exceeded.
- **Thm. A.5** prints $\mu$ where its proof gives $\mu^k$. After two switches or more the printed bound can be negative.

## Reproduction (`reproductions/adhs2018_kido.py`)

| | source | ddma |
|---|---|---|
| converter, $\nu$ | 0.41 | 0.4092 |
| converter, $\varepsilon_1$ | 0.0294176 | 0.0294176 with $\nu = 0.41$; 0.02936 with 0.4092 |
| converter, controller | sketched | impossible as sketched; built for $\delta_0 = 0.0002$, and for $\delta_0 = 0.0005$ on the set enlarged by 0.0551 |
| tank, $\nu'$ | 2.94 | 2.9394 |
| tank, $\varepsilon$ | 0.747678 | 0.747677 with the printed $\mu$; 0.8898 with the right one |

The source has no other numbers. Its figures explain and show no results.

## Comparison

`ddma.late_switches.safety` runs where `ddma.switched_symbolic.safety.continuous` does, on the same lattice. On `dcdc_boost`, with switches up to $\tau / 10000$ late, 32.7 % of the safe set is certified, against 33.9 % without a delay. That is the price of the tolerance. With the source's $\tau / 1000$ nothing is left.

## Limits

- `build_late_switch_model` needs affine modes and one common function. {func}`~ddma.methods.late_switches.late_switch_error` takes any constants, also one function per mode.
- A command may be late but not lost, and must arrive within its period.
- The guarantee holds at the instants $k\tau$ or at the switches. Between them a margin is needed, as for the model without delay.
- Slowly fading modes tolerate little: on the converter a delay of 0.1 % of the period costs a precision of 0.029.
