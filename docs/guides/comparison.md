---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
kernelspec:
  display_name: Python 3
  language: python
  name: python3
mystnb:
  render_markdown_format: myst
---

# Comparing methods

`ddma.comparison` runs every registered method against every other one on the entries of
the {doc}`benchmark suite <benchmarks>` (roadmap item M0.6). Methods are compared within a
*task*, on the same benchmark, with the same data draw and the same metrics. Any method can
be registered, ddma's own or another group's, with one call. The tables on this page are
computed when the documentation is built, so they always show the current code.

## What is compared

A **task** names what a method computes. It owns the metrics that are estimated the same way
for every method, from the result's capabilities only:

| task | result needs | shared metrics |
|---|---|---|
| `model` | `bounds(z) -> (lo, hi)` | `mu`, `bounded_fraction`, `soundness_rate`, `soundness_rate_vertices`, `query_time_s` |
| `invariant_set` | `contains(x)`, `safe_input(x)` | `safe_set_fraction`, `invariance_violation_rate`, `invariance_violation_rate_vertices` |

- `mu` is the conservatism criterion of TAC 2024, Sec. V-A [makdesi2024datadriven]: the
  volume of the model's value set over the volume of $W$, averaged over the part of the
  domain where the model is bounded. For a sound model $\mu \ge 1$ (the value set
  contains $f(z) + W$); a value below 1 shows that the model is unsound. The harness estimates it with
  uniform test points, so it applies to any model, not only to models on a grid.
- `soundness_rate` and `invariance_violation_rate` are empirical checks: random points
  whose true value falls outside the model, and random states of the set whose certified
  input leads outside the set for a random disturbance. A sound method scores 1 and 0. A
  random check can only find a violation, not prove there is none.
- `soundness_rate_vertices` and `invariance_violation_rate_vertices` repeat the same checks
  at every vertex of the disturbance box $W$ as well: a point counts as sound only if it
  passes for the random $w$ and for all vertices ($2^{n_w}$ of them; above 64, the two
  extreme corners and random vertices shared by all points). So they are never better
  than the random checks. They are reported next to them, and only for entries with a
  disturbance. Random $w$ rarely reaches the corners, where the worst case sits for an
  additive disturbance and a convex set: a model built for half of $W$ scores about 0.5
  on the random check of `scalar_map_tac` but 0 at the vertices.

  Why vertices: with an additive disturbance, as in `scalar_map_*` ($f(z) + w$) and
  `lorenz_tac` ($f(x, u) + T_0 w$), the model form of [makdesi2021efficient] (Sec. 3,
  eq. (2)), the values over a box $W = [\underline w, \overline w]$
  form the box $[f(z) + \underline w, f(z) + \overline w]$, so a box contains all of them
  exactly when it contains the vertex values. The same holds for a convex set and any
  $f$ affine in $w$, since the values are then the convex hull of the vertex values. This
  step is elementary (no source). For a non-convex set, such as a union of cells, or $f$
  not affine in $w$, the vertex check is not exact: a gap of the set inside the successors
  can be missed by every vertex (which is why the random check is folded in). The vertex
  metrics are not a soundness test for probabilistic or scenario-based guarantees: those
  tolerate a small violation set, and the vertices have probability zero.
- `safe_set_fraction` is the volume of the certified set over the volume of the safe set,
  estimated with uniform points in the safe set. It needs only `contains`, so sets of any
  shape (cells, boxes, lower sets, zonotopes, ...) are measured with the same ruler.

Each method also reports what only it knows: `n_samples` (data used),
`representation_size` (cells, corners, boxes, ... in the method's own unit), the sizes of
its finite abstraction if it builds one, and a **guarantee summary**: the claim
(`model_containment`, `controlled_invariance`, ...), the relation it rests on if any, the
confidence ($1$ for deterministic, $1 - \beta$ for probabilistic, none if a worst-case
claim rests on estimated assumptions), the assumptions and the sources. A guarantee without
a source is reported as new and unproven. The harness adds `runtime_s`.

```{note}
Assumptions that the methods need but the benchmark records do not hold yet (monotonicity
signs, Jacobian bounds, the disturbance in state units) are kept in
`ddma.comparison.knowledge`, each with where it comes from, until the core records of
roadmap M1 carry assumptions. Assume-guarantee entries (`acc3d_*`) are not compared yet.
```

## The quick comparison

```{code-cell} ipython3
from IPython.display import Markdown

from ddma import comparison as cmp

res = cmp.compare(preset="quick")  # every method, every entry, CI size
Markdown(res.coverage())
```

`-` means the method does not apply to the entry (for instance, a monotone method on the
Lorenz system); the reason is stored with the run:

```{code-cell} ipython3
[(r.method, r.benchmark, r.message) for r in res.runs if r.status == "not_applicable"][:4]
```

The tables, one per task and entry:

```{code-cell} ipython3
Markdown(res.to_markdown())
```

The quick preset is small so that it runs on every CI build in seconds. `preset="full"`
(about a minute and a half) is closer to the experiments of the sources; run it with
`python -m ddma.comparison --preset full` or `pytest -m slow`.

## Adding a method

The result object is read only through optional capabilities, each a protocol:
`BoxBounds` (`bounds(z)`, the box form of a model), `Membership` (`contains(x)`) and
`StaticController` (`safe_input(x)`, the fast path for static full-state controllers).
`ValueSet` (`value_set(z)`, a set-valued model of any shape) and `ControllerProvider`
(`controller()`, a controller that may carry its own state or use outputs) are reserved for
methods that do not fit the box and static forms. A guarantee with a relation states its
direction (`relation_left`), its precision (`epsilon`, `delta`) and whether it is
`two_sided`; `GuaranteeSummary.from_guarantee` fills all of it from a
{class}`ddma.core.Guarantee`.

Register a function `run(benchmark, ctx) -> Outcome`. `ctx.data()` returns the data draw
shared by all methods on that entry; `applies` returns `None` or the reason the method
cannot run on an entry. The result only needs the capabilities of its task: here, a
disc-shaped "invariant set" with a constant input, and a probabilistic guarantee.

```{code-cell} ipython3
import numpy as np


class Disc:
    def __init__(self, c, r, u):
        self.c, self.r, self.u = np.asarray(c), r, np.asarray(u)

    def contains(self, x):
        x = np.atleast_2d(x)
        return np.sum(((x - self.c) / [10.0, 1.0]) ** 2, axis=1) <= self.r**2

    def safe_input(self, x):
        return self.u


@cmp.register(
    "example.disc",
    task="invariant_set",
    applies=lambda b: None if b.id == "acc2d_l4dc" else "example for acc2d_l4dc only",
)
def disc(benchmark, ctx):
    X, U, Xn = ctx.data(100)
    guarantee = cmp.GuaranteeSummary("controlled_invariance", confidence=0.99)
    return cmp.Outcome(guarantee, Disc([20.0, 20.0], 0.5, [0.0]), {"n_samples": len(X)}, "discs")


out = cmp.compare(["acc2d_l4dc"])
cmp.unregister("example.disc")
Markdown(out.to_markdown(task="invariant_set"))
```

The one-step check catches the example: a constant input does not keep the disc invariant,
and its guarantee has no source, so it is reported as new and unproven
(`GuaranteeSummary.status`). A method from a paper also adds a reproduction script and a
test of the paper's reported results (project rule: every implemented method regenerates its
paper's results).

## Command line and export

```text
python -m ddma.comparison --list                          # registered methods and sources
python -m ddma.comparison --preset quick --json runs.json # tables to stdout, runs to JSON
python -m ddma.comparison --benchmarks lorenz_tac --methods ddma.symbolic.bounded_derivatives
```

`Results.to_json` writes every run with its budget, metrics and guarantee;
`Results.table(task, benchmark)` gives the rows for plots.

```{note}
The harness is Python only for now. A MATLAB entry point (running the MATLAB twins of the
methods on `ddma.benchmarks.entry`) is a follow-up.
```
