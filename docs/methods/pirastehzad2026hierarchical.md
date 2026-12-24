# Control through a small system, with an error measured by energy (Pirastehzad, van der Schaft and Besselink 2026)

**Source:** `pirastehzad2026hierarchical` (IEEE Trans. Autom. Control 71(4), 2590-2597, 2026; read in full in the
printed version, from the repository of the University of Groningen), Def. 1, Thms. 1 and 2, Secs. V and VI. Theory register
[R-0164](../theory/R-0164.md).
**Code:** {mod}`ddma.methods.energy_abstraction` ({func}`~ddma.methods.energy_abstraction.energy_abstraction`,
{func}`~ddma.methods.energy_abstraction.energy_interface`,
{func}`~ddma.methods.energy_abstraction.check_energy_abstraction`); the relation itself is in the core
({class}`~ddma.core.EnergyBound`); reproduction `reproductions/tac2026_pirastehzad.py`; tests
`tests/test_energy_abstraction.py`.

Catalogue entry #158 of the [abstraction-methods plan](https://claude.ai/artifact/1pe6XfVMirekhkQQ3acG2s),
wave 13. The version without control is [Pirastehzad et al. 2024](pirastehzad2024comparison.md).

## Status

- MATLAB: planned (full parity, later stage; needs a semidefinite solver).
- Comparison: not comparable because no shared benchmark measures errors by energy; the method gives no safe set, only a bound over a whole run.

## Problem

A large linear system is to be controlled, for example a network with 21 states. Designing on it directly is expensive, so the controller is designed on a
small system and carried over. Both are linear, in continuous time,

$$\dot x_i = A_i x_i + B_i u_i + E_i w_i + F_i d_i, \qquad y_i = C_i x_i, \qquad i = c, a,$$

with an external signal $w_i$ in both and a disturbance $d_c$. No bounds on the signals are known.

## Assumptions

- Linear systems in continuous time, known exactly, without constant terms and feedthrough. $A_c$ need not be stable.
- The control input $u_c$ may take any value, and the interface knows both states and $w_a$.
- Abstract controllers $u_a = L x_a + v_a$ with $L^\top L \preceq \rho I$.

## Abstraction and relation

An interface $(u_c, d_a) = K (x_c, x_a) + G w_a$ makes the joint system stable for every allowed $L$ and gives, in energies,

$$\|y_c - y_a\|^2 \le \gamma \|w_c - w_a\|^2 + \delta (\|w_c\|^2 + \|w_a\|^2) + \mu \|d_c\|^2 + \zeta \|v_a\|^2 + V(x(0))$$

(relation kind `energy_abstraction`). The bound holds up to every time and from all first states; {meth}`EnergyBound.peak <ddma.core.EnergyBound.peak>`
bounds the gap at single times.

## What ddma does

- **The definition alone is not enough** (R-0164, items 6 and 7). For any $\gamma, \delta, \rho$ that some feedback of the large system reaches with $y_c$ alone, an
  abstraction with $y_a = 0$ satisfies it. For a stable large system the interface $u_c = 0$ satisfies it for all $\gamma, \delta, \rho$, if $d_a$ makes the abstraction copy the
  large system; the abstract controller then has no effect at all. So ddma
  - sets $C_a = C_c \Pi$, where $x_c = \Pi x_a$ is the state that belongs to $x_a$;
  - limits how fast the abstraction forgets (`rate`), so that a controller can move it;
  - gives the abstraction no $d_a$ by default. It then runs exactly as designed. `driven=True` adds $d_a$, as in the source; the interface may then again do nothing.
- **One linear step instead of two** [elementary]. The source finds $\Phi, \Psi, W$ from Thm. 2 and then the matrices from the inequality (26). ddma takes only $\Pi$ from
  Thm. 2, or from the user, and then solves Thm. 1 for the abstraction, the interface and the storage together, which is linear for a fixed $\Pi$ (R-0164, item 8). This leaves
  room for an objective: the smallest $t$ with $|K x|^2 \le t V(x)$, so the interface asks for no more input than needed.
- **The rank condition** $\operatorname{rank} \Phi \le n_a$ makes Thm. 2 nonconvex. ddma minimises the trace of $\Phi$ and cuts it to `order` directions, a heuristic. For
  outputs that can be reached directly it returns one state per output, and `order` is then only an upper limit.
- **$\mu$ and $\zeta$ are part of the result.** The source asks only that they exist. $\zeta$ decides how well a constant target is followed, so ddma asks for it. With a
  large $\zeta$ the bound pays for nearly all that $v_a$ does, and the interface may be almost 0.
- **Check.** The inequality with $\mu, \zeta$ and the multiplier for $L$ is decided for the stored numbers in exact arithmetic (fractions), so the solver is not trusted.

## Guarantee

The published Thm. 1 with an exactly checked certificate. When nothing is found, this is no proof that no abstraction exists.

**How to read the bound.** The term $\zeta \|v_a\|^2$ grows with time when $v_a$ holds a constant target. In the example the bound on the energy of the gap over 5 s is 25, the true
value 0.9.

## Complexity

One semidefinite program for $\Pi$ and one for the rest, with matrices of size about $n_c + 4 n_a$, and an exact elimination: one to two seconds for 21 states. The number of unknowns
grows with $n_c^2$; systems with hundreds of states are out of reach.

## Known issues

- **Slips in the source.** The sentence before (32) asks for a sufficiently *small* $\varepsilon$ in $Y_3 = \varepsilon I$; it must be sufficiently *large*. In (27) the last entry of $\Lambda$ should be
  $-\tfrac{1}{2\alpha} I$, not $\tfrac{1}{2\alpha} I$, and in Sec. V $K = X Z$ should be $K = Z X$. The theorems are not affected.
- **The abstract output in Fig. 5 is not constant.** The text chooses the abstract controller so that $y_a = 5$ at all times for all $w_a, d_a$. In the figure $y_a$ starts at 5, falls to
  about 1.5 at once, rises to about 7 after the surge of $d_c$ and settles near 5. So there $d_a$ does move $y_a$. Without $d_a$, ddma's default, $y_a$ is 5 throughout.
- **Useless solutions of the definition**, see above. This is ddma's observation, not in the source or in the papers found that cite it.

## Reproduction

`reproductions/tac2026_pirastehzad.py` (quick tier): Sec. VI, a ladder of ten circuits with ten current sources, $\gamma = \delta = 10^{-4}$, $\rho = 1.5$, target 5. The four rows of ddma satisfy the
definition with these numbers, checked exactly.

| abstraction | mean $y_a$, $t > 3$ | mean $y_c$, $t > 3$ | change of $y_c$ when the target goes from 0 to 5 | largest $\lvert u_c \rvert$ |
|---|---|---|---|---|
| paper, Fig. 5 (two states, $d_a$) | about 5 | about 5 | | about $6 \cdot 10^4$ |
| one state | 5.00 | 4.97 | 4.97 | 91 |
| two states | 5.00 | 4.97 | 4.97 | 91 |
| two states, with $d_a$ | -0.19 | -0.32 | -0.16 | 5.6 |
| $u_c = 0$, with $d_a$ | 3.14 | 3.14 | 0.00 | 0 |

In the third row $d_a$ pulls the abstraction to the circuit, so the target is missed, and $y_c$ even moves a little the wrong way; the controller was designed for $d_a = 0$. The last row is the interface that does nothing; the 3.14
comes from the charge that the surge of $d_c$ leaves on the output capacitor.

## Open

- A better choice of $\Pi$ for systems whose output cannot be reached directly (alternating between $\Pi$ and the rest).
- Interfaces that also know $u_a$, as in [Girard and Pappas 2009](girard2009hierarchical.md); the source's do not.
- A bound for constant targets that does not grow with time.
- MATLAB parity.
