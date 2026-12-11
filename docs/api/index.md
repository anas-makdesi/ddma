# API reference

ddma has two interfaces on one C++ core, with the same methods and the same results.

- {doc}`python`: classes, imported from the top-level package (`from ddma import ...`), plus
  the submodules {mod}`ddma.methods.invariance`, {mod}`ddma.tools.rl` and {mod}`ddma.plotting`.
- {doc}`matlab`: the `+ddma` package, functions on structs (`S = ddma.fit(...)`).

{doc}`../guides/parity` maps every Python name to its MATLAB counterpart.

## Package layout (Python)

| Package | Holds |
| --- | --- |
| `ddma.core` | the general records: systems, sets, partitions, relations, guarantees, abstractions, the finite transition-system contract, frames and order cones, successor oracles |
| `ddma.methods` | one module per method (family of papers), Anas Makdesi's and other groups' alike |
| `ddma.synthesis` | controller synthesis on finite abstractions (`controllers`), games (`games`) and omega-regular specifications (`omega`) |
| `ddma.catalogue` | the method catalogue: one entry per method with its sources, track, complexity and standard recipe |
| `ddma.comparison` | the comparison harness, which reads the catalogue |
| `ddma.benchmarks` | the benchmark suite |
| `ddma.numerics` | shared numerical machinery (interval arithmetic, LMI certificates, small linear programs) |
| `ddma.tools` | adapters to outside tools (reachability tools, game solvers, SCOTS, Gymnasium) |
| `ddma.monitor`, `ddma.plotting`, `ddma.threads` | the assumption monitor, figures, thread settings |

The most used classes are also importable from `ddma` itself.
