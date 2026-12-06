# Benchmark suite

`ddma.benchmarks` collects systems from the literature in one form, so that methods can be
compared on the same problems (roadmap items M0.3, M0.5, M0.6). Each entry is a
{class}`~ddma.benchmarks.Benchmark` record: the system, its sets, the noise, the
specification, structural tags, the source down to the equation, the experiment of the
source and the numbers it reports. Every entry is tested against the paper reproduction in
`reproductions/` and has a MATLAB twin with the same values. To run methods against each
other on the entries, see {doc}`comparison`.

```python
from ddma import benchmarks

benchmarks.ids()  # all entries
benchmarks.ids(tag="monotone")  # a subset
b = benchmarks.get("lorenz_tac")
b.system(x, u, w)  # one step (or a batch of rows)
b.system.simulate(x0, U, W)  # a trajectory
X, U, Xnext = b.sample_data(rng, 10_000)  # data drawn as in the source
b.source.key, b.source.location  # 'makdesi2024datadriven', 'Section V-C, eq. (40)'
```

```matlab
b = ddma.benchmarks.entry('lorenz_tac');
xn = b.system.dynamics(X, U, W);
xs = ddma.benchmarks.simulate(b, x0, U, W);
```

```{note}
`ddma.benchmarks.System` and `ddma.benchmarks.Box` are provisional. They may change without
a deprecation period until roadmap item M1.5, when the records switch to the core system and
set classes. Do not import them outside the benchmark suite.
```

## Entries

| ID | catalogue | system | noise | specification | source |
|---|---|---|---|---|---|
| `acc2d_l4dc` | A1 | cruise control, leader at constant speed, $n_x = 2$, $n_u = 1$ | none | safety | L4DC 2021, Sec. 5.1, eq. (4) |
| `acc3d_adhs` | A2 | cruise control, $n_x = 3$, $n_u = 1$, coordinates $(d, v_1, -v_2)$ | $w \in [-0.1, 0.1]^3$, additive | assume-guarantee (8) | ADHS 2021, Sec. 5, eq. (7) |
| `acc3d_tac` | A3 | cruise control with known part $g$ and unknown monotone part | $w \in [-2, 2]$, through $T_0$ | assume-guarantee (39) | TAC 2024, Sec. V-B, eq. (38) |
| `lorenz_tac` | A6 | controlled Lorenz system, Euler step $T_0 = 0.01$ | $w \in [-0.5, 0.5]^3$, through $T_0$ | maximal controlled invariant in $X$ | TAC 2024, Sec. V-C, eq. (40) |
| `scalar_map_tac` | A7 | static monotone map on $[-\pi, \pi]^2$ | $w \in [-0.1, 0.1]$ | none (fitting) | TAC 2024, Sec. V-A, eq. (37) |
| `scalar_map_thesis` | A7 | static map with bounded derivatives on $[-\pi, \pi]^2$ | $w \in [-0.1, 0.1]$ | none (fitting) | thesis, Sec. 3.4, eq. (3.36) |

Deviations from the printed sources are recorded in each entry's `notes`:

- `lorenz_tac`: eq. (40) of TAC 2024 prints the first line as $\sigma(x - y + w_1) T_0$.
  The Jacobian bounds printed in the same section and the true disturbance bound
  $w T_0 = 0.005$ fit $x + (\sigma(y - x) + w_1) T_0$, the standard Lorenz form, which the
  entry and `reproductions/tac_lorenz.py` use.
- `acc2d_l4dc` is marked *partial*: the paper does not state the input set; the entry uses
  $U = [-0.4 g, 0.4 g]$ from the original experiment script, as the reproduction does.

## The record

The types are concrete for now (vectorised callables and boxes). The record is built so that
later entries fit without changing it:

- `system.time` is `"discrete"`, `"continuous"` or `"map"` (a static map with no state);
  `system.known_part` holds a known part $g$ when the source has one.
- Sets are objects with `dim`, `contains` and `sample`; zonotopes or polytopes add a new set
  type, not a new field.
- `noise` separates the process disturbance $W$, measurement noise and, for stochastic
  systems, a distribution; `noise.kind` is `"none"`, `"bounded"` or `"stochastic"`.
- `spec.kind` covers safety, reach-avoid, assume-guarantee contracts and LTL formulas over
  named sets.

In roadmap item M1.5 the `system` field switches to the core system classes, and the sets to
the set protocol of M3.

## Adding an entry

1. Write `src/ddma/benchmarks/<id>.py` with a `benchmark()` function, and register it in
   `ddma/benchmarks/__init__.py`. Copy every value from the source and cite it in `source`
   (key of `docs/references.bib`, section and equation); a value that is not in the source
   goes in `notes` and makes the status `"partial"`.
2. Write `matlab/+ddma/+benchmarks/<id>.m` with the same fields and add the ID to
   `ids.m`; regenerate the reference with `python matlab/tests/make_reference_benchmarks.py`.
3. If a reproduction script exists, add a test in `tests/test_benchmarks.py` that compares
   the entry with it.
