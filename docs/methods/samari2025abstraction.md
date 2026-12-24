# Symbolic control from one short recording (Samari, Zaker and Lavaei 2025)

**Sources:** `samari2025abstraction` (L4DC 2025, PMLR 283, whose numbering is used; its extended version
arXiv:2412.03892v1 prints the example system), Lemma 1, Thms. 1 and 2, Remarks 4, 5, 8. The feedback that cancels the nonlinear terms from
data: `depersis2023learning`, Lemma 1, Thm. 2. Example system: `guo2020learning` (as cited there). Theory register [R-0154](../theory/R-0154.md).
**Code:** {mod}`ddma.methods.data_interface` ({func}`~ddma.methods.data_interface.record`,
{func}`~ddma.methods.data_interface.design_interface`, {func}`~ddma.methods.data_interface.build_interface_model`,
{func}`~ddma.methods.data_interface.interface_safety_controller`); reproduction `reproductions/l4dc2025_samari.py`; tests
`tests/test_data_interface.py`.

Catalogue entry #104 of the [abstraction-methods plan](https://claude.ai/artifact/1pe6XfVMirekhkQQ3acG2s),
wave 11. It uses the lattice model of [Pola, Girard and Tabuada 2008](pola2008approximately.md) with a feedback in between, so
the system itself need not forget its initial state.

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: registered (`ddma.data_interface.safety`, `ddma.data_interface.reach`), on polynomial entries without disturbance.

## Problem

An unknown system $x^+ = A \mathcal M(x) + B u$ with a known list of monomials $\mathcal M(x)$. Given one short recording
without noise, find a finite model and a way to use its controllers on the real system.

## Assumptions

- The list contains every monomial of the system and every state. A bound on the degree is enough.
- No disturbance, no measurement error, neither in the recording nor later. ddma refuses a longer recording that no $A, B$ explain.
- The monomials have full row rank on the recording (Remark 5). ddma's model needs it for monomials and inputs together, which takes at least
  as many transitions as monomials plus inputs.
- The recording must be of a size comparable to the domain of the model. Otherwise small errors of the identified coefficients grow, and ddma refuses.
- At least three transitions more than monomials plus inputs. With fewer, ddma cannot see that the data are inexact or that a monomial is missing, and
  the guarantee says so.
- **Matching:** the input can cancel every nonlinear term, and the linear rest can be stabilised. This is exactly the class for which the source's conditions
  have a solution, given full row rank and a state set with interior points (R-0154, item 3). Example: a term $x_2^2$ in the first equation of the example below, where the input does not act, is refused.

## Abstraction and relation

From the recording: a feedback $k(x)$ with $A \mathcal M(x) + B k(x) = F x$ and a matrix $P$ in whose norm $F$ contracts by a factor
$c < 1$. The finite model has the points of a lattice as states, and the successor of $q$ under $\hat u$ is the lattice point nearest to
$A \mathcal M(q) + B \hat u$. The **interface** turns the model's input into the real one,

$$u = \hat u + k(x) - k(q),$$

so that after one step the difference $x - q$ has become $F (x - q)$ plus the rounding. The simulation function is $S(x, q) = (x - q)^\top P (x -
q)$, and the relation $\|x - q\|_P \le r$ is an $\varepsilon$-approximate alternating simulation with
$\varepsilon = \sqrt{\lambda_{\max}(P) / \lambda_{\min}(P)}\; \eta / (1 - c)$ for a lattice at distance at most $\eta$ from every state.

**The input set.** The real input differs from the model's input. ddma enables $\hat u$ at $q$ only if $u$ stays in $U$ for every $x$
related to $q$.

## Main results (R-0154)

- (Item 1, correction.) The relation above. Theorem 2 of the source has no condition on the input set and is false without one.
- (Item 2, ddma.) One recording is enough, and it also gives the finite model.
- (Item 3.) The class of systems; "if" by `depersis2023learning`.
- (Item 7, ddma.) The effect of rounding and of terms not cancelled exactly on the domain; $10^{-3} \eta$ is reserved for it.
- (Item 6, ddma.) The precision above is the source's for the best choice of its constants $\mu, \gamma, \eta_1$.

## Guarantee

`new_unproven`: the source's construction with the proofs of R-0154, all elementary. Assumed and not certified: the form of the system, exact data, rounding (its
effect on a step is estimated and allowed for).

## Use

```python
import numpy as np
from ddma.core import Box
from ddma.methods.data_interface import (
    build_interface_model,
    design_interface,
    interface_safety_controller,
    record,
)
from ddma.methods.matrix_zonotope_nonlinear import MonomialBasis


def step(x, u):  # unknown to the method
    return np.stack([x[:, 0] + 0.2 * x[:, 1], x[:, 1] + 0.2 * (x[:, 0] ** 2 + u[:, 0])], 1)


rng = np.random.default_rng(0)
x, u = rng.uniform(-0.5, 0.5, (12, 2)), rng.uniform(-2.5, 2.5, (12, 1))
rec = record(x, u, step(x, u), MonomialBasis.up_to_degree(2, 0, 2))
safe, U = Box([-0.5, -0.5], [0.5, 0.5]), Box([-2.5], [2.5])
model = build_interface_model(
    rec, design_interface(rec), np.linspace(-2.5, 2.5, 21)[:, None], safe, U, eta=0.004
)
controller = interface_safety_controller(model, safe)
controller.safe_input([[0.3, -0.2]])
```

Reach-avoid and automaton goals: {func}`ddma.core.label_balls` and {func}`ddma.core.tracking_controller` on the model.

Goals that limit the input (labels on the model's inputs) are refused, because the real input differs from the model's.

`design_interface` needs CVXPY. A large weight in `input_weights` gives a gentler feedback, which leaves more of $U$ to the model but
contracts less. `objective` picks the design by any score, for example the number of winning states.

## Complexity

A few semidefinite programs with blocks of size $2 n_x$; one evaluation of the monomials per lattice point and input. The number of
lattice points grows exponentially with $n_x$.

## Known issues

- **Theorem 2 is false as stated** (MAJOR). In the source's own example take the model at $0$ with the input 2.5 (the largest allowed) and the
  real state at $(0, -0.5)$. The interface asks for the input 4.99. With every allowed input the simulation function is at least 1.74 after the step, and the theorem
  promises at most 1.52. The relation of Theorem 1 is left in the same way from $(0, -0.1519)$, which is related to $0$. A controller from the source's model can therefore ask for inputs that the system does not have.
- **"Just two trajectories" does not cover the finite model** (MAJOR for the title's claim). Section 2.5 runs the real system from every lattice point under every symbolic
  input, at least $3.8 \cdot 10^5$ experiments per symbolic input in the example. The text compares 18 samples with the 1,100,794 of another method. With
  ddma's step the recording is enough, if monomials and inputs together have full row rank.
- The error term of Remark 8 misses the cross term: $(\beta_1 \beta_2 + \delta)^2$ is right in place of $\beta_1^2 \beta_2^2 + \delta^2$.
- The printed $\psi = 0.0014$ is not the value of its formula ($7.56 \cdot 10^{-4}$), so $\bar\psi$ and $\varepsilon$ are larger than needed: 0.1831 printed, 0.1346 from the
  formula, 0.0381 with the best $\mu$. This error is on the safe side.
- With $\varepsilon = 0.1831$ no lattice point is certainly in the target of the source's second problem: the relation allows errors of 0.166 and 0.158 in the two states, and the target is 0.15 wide on each side of
  its centre. So the printed $\varepsilon$ does not cover the experiment of Fig. 2. ddma certifies its own controller from that start.

## Reproduction

`reproductions/l4dc2025_samari.py` (quick tier): $x_1^+ = x_1 + 0.2 x_2$, $x_2^+ = x_2 + 0.2 (x_1^2 + u)$, $U = [-2.5, 2.5]$, own recordings of nine transitions.

| | source | ddma |
|---|---|---|
| $\Theta$ for the printed $P$ and feedback | printed to four digits | equal within $5 \cdot 10^{-5}$ |
| conditions (14a) to (14c) | two trajectories | hold with two, and with one |
| $\psi$, $\bar\psi$, $\varepsilon$ | 0.0014, 0.1414, 0.1831 | 0.00076, 0.0764, 0.1346 from the formulas; $\varepsilon = 0.0381$ (item 6); 0.0139 with ddma's design |
| stay in $[-0.5, 0.5]^2$ | one run (Fig. 1) | certified for 91 % of the set |
| reach $[0.7, 1]^2$, avoid $[-0.5, 0.5] \times [-1, 0.5]$ | one run (Fig. 2) | certified for 48 % of the start set, with the start of Fig. 2 |

The state set of the second problem is not stated; $[-1, 1]^2$ is read off Fig. 2. From many states of the start set $[-1, -0.6] \times [-1, -0.5]$ every
input leaves that square in the first step (for example from $(-1, -0.5)$), so no method can certify all of it.

## Open

- Noise in the data or a disturbance (`samari2026datadriven` surveys later work of the group for reduced models).
- Nonlinear terms outside the range of $B$: only an approximate cancellation is possible (`depersis2023learning`).
- A joint choice of feedback and symbolic inputs that wins most states; ddma tries a small list of designs.
- MATLAB parity.
