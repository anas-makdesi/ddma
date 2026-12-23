# Bisimulation learning for deterministic integer programs (Abate et al. 2024)

**Source:** `abate2024bisimulation` (Abate, Giacobbe and Schnitzer, "Bisimulation Learning", CAV
2024), read in full as arXiv:2405.15723v1 on 2026-12-23; the version of the publisher was
compared on the same day (same theorems and table numbers). The authors' files (doi:10.5281/zenodo.11109292, MIT licence) were read and not run. The
extension to several successors is {doc}`abate2025branching </methods/abate2025branching>`.
Theory register: [R-0117](../theory/R-0117.md).
**Code:** {mod}`ddma.methods.integer_program`, {mod}`ddma.methods.bisimulation_learning`;
reproduction `reproductions/cav2024_abate.py`; tests `tests/test_bisimulation_learning.py`. Needs the
solver Z3 (`demoura2008z3`): `pip install "ddma[smt]"`.

Catalogue entry #87 (wave 8).

## Status

- MATLAB: planned (full parity, later stage).
- Comparison: not comparable because the method answers questions about a program without inputs on
  integers, and every benchmark of the harness has real states and a controller or a one-step image to
  compute.

## System class

A deterministic program $x^+ = T(x)$ on $S \subseteq \mathbb{Z}^n$, with $T(S) \subseteq S$ (proven
first), and finitely many propositions given by predicates on the state. $S$ may be infinite. $T$ may
have cases and products of variables; with products Z3 may fail to decide, and ddma then says so.

## Method

1. **Classifier** $f$: the propositions of the state, then a small decision tree with affine tests
   $w^\top \varphi(x) + w_0 \ge 0$ for each set of propositions (Sec. 4.2). $\varphi(x) = x$ unless
   features are given.
2. **Next class** $g(c)$ and **ranking function** $h_c(x) = \eta^\top \varphi(x) + \eta_0$ of each class.
3. **Conditions** (Thm. 3, (2) and (3)): from a state of class $c$ the next state lies in $g(c)$, or
   it lies in $c$ again and $h_c$ has fallen.
4. **Loop** (Sec. 4.1): Z3 chooses the parameters from sampled states; Z3 then looks for a state of $S$
   that breaks the conditions; that state becomes a sample. No such state: proven. No parameters:
   a larger tree.

{func}`~ddma.methods.bisimulation_learning.learn_bisimulation` returns the result, `check` decides a
formula of linear temporal logic without "next".

## Guarantee

States of one class show the same observations in the same order; only the number of repetitions may
differ. So the program and the graph $c \to g(c)$ satisfy the same formulas without "next" (Thm. 1),
and a formula holds from all states of a class or from none. With `strong=True` every step is counted
and "next" is allowed. The proof is over all integers, without overflow, and trusts Z3.

**Example.** Euclid's algorithm by subtraction (Fig. 1): replace the larger of $x, y$ by the difference
until $x = y$. Three classes: finished; $x, y \ge 1$ and not equal, which goes to "finished"; and the
rest, which stays for ever. Example: $(3, 5)$ ends after three steps at $(1, 1)$; $(0, 4)$ never ends.

## Complexity

The number of states does not matter; the shape of the classes does. The learner's problem has
products of Boolean and integer unknowns, one constraint per sample. One observation in need of three
tests takes seconds, four or more can take minutes or fail. The search need not end, because
some programs have no finite bisimulation (Fig. 9).

## Reproduction (`reproductions/cav2024_abate.py`)

**Table 2.** All 12 programs, as in the source. ddma proves for all integers which starting values end:

| program | ends exactly when |
|---|---|
| term-loop-1 | $x \ge 0$ |
| term-loop-2 | $x \le 0$ or $y < 0$ |
| audio-compr | $x > 0$ |
| euclid | $x = y$, or $x > 0$ and $y > 0$ |
| greater | $x < 0$ or $x \le y$ |
| smaller | $x < 0$ or $y \le -x$ |
| conic | $x < 0$ or $x \le y$ or $y \le -x$ |
| disjunction, parallel | always |
| quadratic | $x \ne -1, 0, 1$ |
| cubic, nlr-cond | $x \ge 2$ |

So the "term" version of each program always ends, and the "not term" version does not. The programs
follow the C files (bound 10,000 for the cubic one, as in `non-linear-2-nonterm.c`). The authors' Python
file writes four of them differently, and there ddma proves: audio-compr ends exactly when $x \ne 0$,
quadratic when $x \ge 2$, cubic (with $4x^3$) when $x \ge 1$, nlr-cond when $x \ge 2$. Their term-loop-1 also
has a flag for "finished" as a second variable.

**Table 1.** Two clocks with rates 1 and 2, six values of $r$, up to $2.5 \cdot 10^8$ states:

| variant | clocks stay within $r$: G(safe) | clocks agree again and again: GF(sync) |
|---|---|---|
| sf (reset) | yes | yes |
| usf (no reset) | no | no |

The source prints only times and no answers, so the table shows ddma's own answers for the authors'
Python models. Starting values are $y = 0$ with $0 \le x \le 0.8\,r$ (sf) and $0 \le x \le r/10$ (usf), as
in the authors' files `synch_tte/tte_*.smv` (for $r = 5000$ theirs go to $0.6\,r$); the second is a part of theirs, so "no" holds for theirs too. The
"no" for G(safe) comes from the single start $(0, 0)$. For the starting values of the `con_usf` files
($x \ge r/10$, $y \le r/10 + 2$; for $r = 5000$: 400 and 402) and $r \ge 100$ the same model stays safe (see below).

ddma keeps both propositions in one bisimulation (6 classes); the authors' templates keep only "safe".
For usf $S$ is restricted to $0 \le 2x - y \le r/5$, which no step changes. On all $x, y \ge 0$ the
answers are the same and the search takes up to about half a minute.

Each instance usually takes 0.1 to 8 s in a cloud session (once 36 s, for disjunction), against 0.2 to 4.2 s printed for the authors' tool on
their machine with hand-made templates.

Not reproduced (`docs/REPRODUCTION.md`): the columns of nuXmv, CPAChecker and Ultimate, and all
printed times.

## Known issues in the source

In the paper:

- Table 1 prints 2500 states for $r = 100$; the rule $r \cdot 2.5\,r$ that gives the other rows gives
  25,000.
- Thm. 3 says the next class of $c$ is $g(c)$ for every $c$; this needs a class with a state (R-0117).

In the authors' files (read, not run):

- **No lower bound on ranking functions.** The paper asks for values in $\mathbb{N}$; the code asks only
  that an affine function falls. On all integers this accepts false statements. Example: $x$ falls
  by one while $x \le 0$, goal $x \ge 1$. The function $h(x) = x$ falls at every step, yet no run reaches
  the goal. The answers for the programs of Tables 1 and 2, in the C and in
  the Python versions, hold with the bound too: ddma proves them.
- An answer "unknown" of Z3 to the verifier counts as "no counterexample", and the loop returns its
  last candidate after 30 rounds, proven or not.
- **The two clock protocols are one function.** For $x, y \ge 0$ the Python models of the TTEthernet and
  the interactive convergence protocol agree (proven), so Table 1 has 12 different instances, not 24.
- **"Unsafe" is safe from most starts.** Without the reset the safe set is left exactly from
  $y \ge 2x$ (or when it is already left). From other starts with $x \le r$ both clocks stop at $x = r + 1$. Example:
  $r = 1000$, start $(1, 0)$ stops at $(1001, 2000)$ with difference 999.
- `con.smv` (interactive convergence for nuXmv; also `synch_tte/con_sf_1000_*.smv`) is another system than the Python model: it also
  resets at $x = r/2$, and only when the clocks differ by at most $r/2$. From its own start $(760, 0)$ the
  clocks differ by 520 at $x = 1000$, so there is no reset, and the next value 1001 lies outside the
  declared range.
- **Three files hold another program.** `cubic-nonterm.c` has the text of `greater-term.c`, a program that
  always ends, and the scripts for CPAChecker and Ultimate both use it for the "not term" entry of the cubic
  program. `smaller-term.smv` and `smaller-nonterm.smv` have the text of `greater-term.smv` and
  `greater-nonterm.smv`.
- The verifier only looks at steps that stay in the box, for most instances $[0, r] \times [0, 2.5\,r]$. Runs of usf leave this
  box at $x = r + 1$, so nothing is shown about them there. ddma asks for $T(S) \subseteq S$.

## Deviations from the source

- **A lower bound:** $h_c(x) \ge 0$ where the run stays in the class (R-0117, item 4).
- **Templates found by the search:** trees grow for the observations in conflict, and leaves choose
  their class. The authors write one template per program by hand.
- **Integer parameters in growing ranges**, so each stage ends when Z3 answers (R-0117, item 6).
- **More from each counterexample:** ddma also adds far counterexamples and later states of
  the run, and gives states whose runs come to rest with different observations different classes
  (R-0117, item 7).
- **Start values** enter through `initial`; the answer also names one start from which the formula fails.
