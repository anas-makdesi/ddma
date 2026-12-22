# IntervalMDP.jl as an outside solver for interval Markov decision processes

**Sources:** `mathiesen2024intervalmdp` (tool paper, ADHS 2024; read in its arXiv version:
Secs. 2, 3, 5 and the appendices), `givan2000bounded` (bounded-parameter MDPs and
order-maximizing distributions; cited through the tool paper, not read for ddma) and the
tool's source code (release 0.7.0 and commit `da2ccb9` of 9 December 2026). **Code:**
{mod}`ddma.tools.probabilistic`; reproduction `reproductions/adhs2024_mathiesen.py`; workflow
`.github/workflows/outside-tools-intervalmdp.yml` (the only place the tool runs in CI).

IntervalMDP.jl is a Julia package under the MIT licence. It computes the best probability of
reaching or avoiding a set of states when the transition probabilities are known only up to
intervals. Abstractions of stochastic systems often have this form. ddma runs the tool as its
own process, exchanges files with it and ships none of its code.

## Status

- MATLAB: Python only because the tool is an outside Julia program driven through files.
- Comparison: not comparable because it solves a finite stochastic model and ddma has no stochastic benchmark or abstraction method yet.

## The model

An interval MDP has finitely many states $S$ and, in each state $s$, a nonempty finite set of
actions $A(s)$. For each action there are bounds
$\underline P(s, a, t) \le \overline P(s, a, t)$ on the probability of going to $t$, and the
next state is drawn from some distribution in

$$\Gamma_{s,a} = \Big\{ p : \underline P(s,a,t) \le p(t) \le \overline P(s,a,t)\ \ \forall t,\ \ \sum_t p(t) = 1 \Big\}.$$

The bounds must satisfy $\sum_t \underline P(s,a,t) \le 1 \le \sum_t \overline P(s,a,t)$
(`mathiesen2024intervalmdp`, Sec. 2), which holds exactly when this set is not empty
[elementary]. {class}`~ddma.tools.probabilistic.IntervalMDPModel` stores
the bounds as sparse arrays and checks these conditions. It is a plain input record of the
tool adapters: it is not part of ddma's core and states no relation to a concrete system.

A state without actions is refused. Giving such a state a self-loop is a modelling choice: a
blocked state then counts as staying safe, unless it is also put in the set to avoid.

## What is computed

{func}`~ddma.tools.probabilistic.solve_with_intervalmdp` covers three problems: reach a set $G$,
reach $G$ without entering a set $O$ before, and never enter $O$. The initial state counts as
step 0. For reaching within $K$ steps the value is
(`mathiesen2024intervalmdp`, eqs. (1)-(2))

$$V_0 = \mathbf 1_G, \qquad V_k(s) = \max_{a \in A(s)}\ \min_{p \in \Gamma_{s,a}} \sum_t p(t)\, V_{k-1}(t) \quad (s \notin G), \qquad V_k(s) = 1 \quad (s \in G).$$

Here $\min_p$ is the *pessimistic* case and $\max_p$ the *optimistic* one, and the actions may
also minimize. The inner problem is solved exactly by sorting the successors by their value
and giving them as much probability as the bounds allow (`mathiesen2024intervalmdp`, Sec. 4,
after `givan2000bounded`).

## How far the values can be trusted

| Problem | Horizon | Returned value (`bound`) |
| --- | --- | --- |
| all three | $K$ steps | the value itself, up to rounding (`"exact"`) |
| reach, reach-avoid | infinite | at most the true value (`"lower"`) |
| never enter $O$ | infinite | at least the true value (`"upper"`) |

- **The stopping rule is no error bound.** With an infinite horizon the tool stops when no
  value changes by `eps` or more, and the true value can still be far away. In a two-state
  chain that reaches the goal with probability 0.01 per step, `eps = 1e-3` stops near 0.9
  although the true value is 1 (a test checks this).
- **Which side the error is on** follows from the iteration: $V_k$ is the value of the first
  $k$ steps, which can only grow with $k$ for reaching and only fall for staying safe
  [elementary]. So a pessimistic reach value is a guarantee also when the iteration is cut
  off. A pessimistic safety value with an infinite horizon is **not** one, and neither is an
  optimistic reach value read as "at most this likely"; use a finite horizon for these.
- **Rounding.** The tool computes in double precision and does not bound its rounding errors.
- **Rows that sum to 1 only up to rounding.** The tool refuses a lower sum above 1 or an upper
  sum below 1, even by $10^{-16}$, which happens for ordinary probabilities stored as equal
  bounds. ddma therefore widens every row with several successors whose lower or upper sum is
  within rounding of 1, and reports how many (`widened`). The relative change is about
  $10^{-12}$, or the amount by which the sum misses 1 (at most $10^{-9}$). A larger
  $\Gamma_{s,a}$ can only lower a pessimistic and raise an optimistic value [elementary], so
  those two guarantees stay valid. The column `bound` above refers to the widened model; the
  value moves by at most about the number of steps times the change.

## Which strategies can be trusted

Release 0.7.0 can return a wrong strategy for an infinite horizon when several actions are
equally good (when reaching is maximized or staying safe is minimized). A four-state example (`test_real_tool_strategy_that_stays_for_ever`): in state 3
the first action stays there for ever and the second goes to the goal. The tool computes the
right value, 1, but returns "stay", which reaches the goal with probability 0. The reason is in
`src/strategy_cache.jl`: the test whether the action found so far is still available uses the
number of the state in place of the action. In every state whose number, counted from 1,
exceeds the number of actions, that action is forgotten and the first of the best is taken. The tool's repository has since fixed this (the pinned
commit returns "go"), but no release contains the fix yet (checked 22 December 2026).
`setup_intervalmdp(revision="da2ccb9aae9fb410d8991db25a5bf5e032506c01")` installs that commit.

With `strategy=True`, ddma therefore has the tool compute the value again with the returned
strategy fixed (`strategy_value`), marks per state whether this confirms the strategy
(`strategy_holds`), and warns when it does not. Finite-horizon strategies depend on the step,
are not affected by the error, and can always be checked.

With an infinite horizon the second computation is cut off as well, on the same side as the
first. What it can show depends on the problem [elementary]:

| Infinite horizon | `strategy_value` for the strategy's true value | Check |
| --- | --- | --- |
| maximize reach, minimize safety | on the cautious side | True is reliable; False means "not confirmed" and can also come from a slow iteration |
| minimize reach, maximize safety | on the favourable side | impossible: `strategy_holds` is None |

Example for the second row (`test_no_check_where_the_cut_off_hides_a_failure`): one action
enters the set to avoid with probability $5 \cdot 10^{-7}$ in every step and otherwise stays,
the other enters it once with probability $9 \cdot 10^{-7}$ and is safe afterwards. With
`eps = 1e-6` the iteration stops after one step and prefers the first action, whose true
safety probability is 0. The later commit of the tool does not change this.

## Use

```python
from ddma.tools.probabilistic import IntervalMDPModel, setup_intervalmdp, solve_with_intervalmdp

setup_intervalmdp()  # once; needs Julia 1.11 or later
model = IntervalMDPModel.from_dense(lower, upper)  # arrays (states, actions, states)
s = solve_with_intervalmdp(model, reach=[2], horizon=100, strategy=True)
s.value, s.strategy  # probability per state; pair (row of the model) per step and state
```

The tool gives every state the same number of actions. For a state with fewer, ddma repeats
its shortest row, which changes neither the maximum nor the minimum [elementary], and
translates the strategy back. {func}`~ddma.tools.probabilistic.write_bmdp_tool` and
{func}`~ddma.tools.probabilistic.read_bmdp_tool` handle the text format of bmdp-tool, which
IntervalMDP.jl also reads.

Not used from the tool: rewards, automaton products, factored models, the GPU, and the
interval value iteration of the unreleased version. The last one is meant to bound the error
from both sides, but at commit `da2ccb9` it can stop with a wrong value and a reported gap of
0: in a four-state chain where one action leads to the avoid set and another reaches the goal
in two steps, it returned 0 after one iteration, and the true value is 1 (run in CI on
22 December 2026). Its second bound follows the actions chosen for the first one, so it is not
an upper bound on the best value.

## Checks and reproduction

All of the following run in CI with release 0.7.0 and with commit `da2ccb9`:

- **The tool paper's example** (three states, Sec. 3.1 and Fig. 1). The paper prints no value.
  For 10 steps ddma gets the values printed in the tool's documentation, 0.95977160640,
  0.9710050144 and 1; for the paper's 100 steps, 1 up to $4 \cdot 10^{-15}$.
- **The robot model of Table B.1**: 207 states, 4 actions and 2784 transitions, as printed.
  With the query of Sec. 5 (200 steps, largest pessimistic probability) the values agree with
  plain value iteration in Python to $2 \cdot 10^{-13}$. The paper gives no values.
- **Random models** (25 states, 1 to 3 actions): all three problems, pessimistic and
  optimistic, maximizing and minimizing, 1 step, 12 steps and infinite horizon agree with
  value iteration in Python, whose inner step is checked against linear programs.
- **The bmdp-tool file** written by ddma is read by the tool and gives the same values, when
  all lower bounds are positive. With a lower bound of 0 the tool's reader stops with an
  error, in both versions (it takes the layout of the upper bounds from the nonzero lower
  bounds). `solve_with_intervalmdp` does not use that reader and accepts zero lower bounds.

The run times of Fig. 4 are not reproduced (see "Not yet reproduced" in
{doc}`the reproduction page </guides/reproduction>`): 34 of the 35 models are not published
with the paper.
