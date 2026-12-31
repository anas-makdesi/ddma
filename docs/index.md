# ddma: data-driven models and abstractions

**Learn a guaranteed model of an unknown system from data, then build controllers that are
provably safe for the real system.**

ddma takes measured transitions of a system whose dynamics are partly unknown and returns a
*set-valued* model that is guaranteed to contain the true dynamics. It needs no model class:
only a structural assumption (the unknown part is **monotone**, or its **derivatives are
bounded**) and a bound on the disturbance. From that model it builds a finite abstraction and
synthesizes controllers (safety, reach-avoid) whose guarantees carry over to the real system.
It can also compute **safe operating envelopes directly from the data**, without a grid.

```{image} figures/scalar_map.png
:alt: Tightest model consistent with 25 noisy samples of an unknown monotone map
:width: 560px
:align: center
```

## The pipeline in four steps

::::{grid} 1 2 4 4
:gutter: 2

:::{grid-item-card} 1. Data
Transitions $(x_k, u_k, x_k^+)$ of the real system: logged, simulated or measured online.
:::

:::{grid-item-card} 2. Model
The tightest set-valued model consistent with the data and the assumptions.
:::

:::{grid-item-card} 3. Abstraction
A finite system on a grid of cells that over-approximates every possible behaviour.
:::

:::{grid-item-card} 4. Controller
The maximal safe set and the inputs that keep you in it: a controller, or a safety filter
around any other one.
:::
::::

## Where to start

- New to ddma: read {doc}`getting-started/concepts`, then work through the
  {doc}`tutorials <tutorials/index>` in order. Each one builds on the previous one.
- Working in MATLAB: {doc}`guides/parity` lists the MATLAB counterpart of each
  Python function and what is in Python only so far.
  The tutorials show the MATLAB calls next to the Python ones.
- Looking for a function: {doc}`api/index`.

## Install

```bash
pip install ddma
```

MATLAB (R2023b or newer): download `ddma-<version>.mltbx` from the
[releases page](https://github.com/anas-makdesi/ddma/releases) and open it in MATLAB.

Details, including Octave, installing from a clone and supported systems:
{doc}`getting-started/installation`.

```{toctree}
:hidden:
:caption: Getting started

getting-started/installation
getting-started/concepts
getting-started/chaining
theory/index
```

```{toctree}
:hidden:
:caption: Tutorials

tutorials/index
tutorials/01-scalar-map
tutorials/02-cruise-control
tutorials/03-pendulum
tutorials/04-online-learning
tutorials/05-rl-safety-filter
tutorials/06-gridless-envelopes
tutorials/07-assumption-monitor
```

```{toctree}
:hidden:
:caption: Guides

guides/parity
guides/behaviours
guides/benchmarks
guides/comparison
guides/composition
guides/hybrid
guides/heated-rod
guides/pipe
guides/certificates
guides/planning
guides/players
guides/joint-goals
guides/constants
guides/implicit
guides/data
guides/time
guides/envelopes
guides/frames
guides/symmetry
guides/measurements
guides/noisy-readings
guides/families
guides/growing-data
guides/changing-systems
guides/games
guides/monitor
guides/performance
guides/random-systems
guides/random-guarantees
guides/random-modes
guides/random-distance
guides/random-continuous-time
guides/reproduction
guides/sets
guides/specifications
guides/stochastic
guides/testing
```

```{toctree}
:hidden:
:caption: Methods

methods/index
```

```{toctree}
:hidden:
:caption: API reference

api/index
api/python
api/matlab
```

```{toctree}
:hidden:
:caption: About

about/citing
about/changelog
about/roadmap
about/follow-ups
```
