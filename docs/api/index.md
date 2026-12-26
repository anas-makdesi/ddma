# API reference

ddma has two interfaces on one C++ core. What exists in both gives the same results; most
methods added since December 2026 are in Python only so far.

- {doc}`python`: classes, imported from the top-level package (`from ddma import ...`), plus
  the submodules {mod}`ddma.methods.invariance`, {mod}`ddma.tools.rl` and {mod}`ddma.plotting`.
- {doc}`matlab`: the `+ddma` package, functions on structs (`S = ddma.fit(...)`).

{doc}`../guides/parity` maps the Python names to their MATLAB counterparts.

## Package layout (Python)

| Package | Holds |
| --- | --- |
| `ddma.core` | the general records: systems, sets, partitions, relations, guarantees, abstractions, the finite transition-system contract, frames and order cones, symmetries, controllers that read with an error, successor oracles |
| `ddma.methods` | one module per method (family of papers), Anas Makdesi's and other groups' alike; next to each, its catalogue recipe (`<module>_recipe`: the standard way to run the method on a benchmark entry) |
| `ddma.synthesis` | controller synthesis on finite abstractions (`controllers`), games (`games`) and omega-regular specifications (`omega`) |
| `ddma.catalogue` | the method catalogue: one entry per method with its sources, track, complexity and standard recipe; the recipes register themselves (`BUILTIN_RECIPES`), and the helpers they share live here |
| `ddma.comparison` | the comparison harness, which reads the catalogue |
| `ddma.benchmarks` | the benchmark suite |
| `ddma.numerics` | shared numerical machinery (interval arithmetic, LMI certificates, small linear programs) |
| `ddma.tools` | adapters to outside tools (reachability tools, game solvers, SCOTS, Gymnasium); the recipes of the reachability tools sit in `ddma.tools.reach` |
| `ddma.monitor`, `ddma.plotting`, `ddma.threads` | the assumption monitor, figures, thread settings |

The most used classes are also importable from `ddma` itself.
