"""Benchmark suite: systems from the literature with their sets, noise and specification.

Each entry is a :class:`Benchmark` record built by a module ``ddma.benchmarks.<id>`` and
cites its source down to the equation (keys of ``docs/references.bib``). The entries and
their IDs follow the benchmark catalogue of the ddma research programme; roadmap items M0.3
(this skeleton) and M0.5 (further deterministic entries).

>>> from ddma import benchmarks
>>> b = benchmarks.get("lorenz_tac")
>>> b.system.n_x, b.source.key
(3, 'makdesi2024datadriven')
>>> benchmarks.ids(tag="monotone")
['acc2d_l4dc', 'acc3d_adhs', 'acc3d_tac', 'scalar_map_tac']
"""

from collections.abc import Callable

from . import acc2d_l4dc, acc3d_adhs, acc3d_tac, lorenz_tac, scalar_maps
from ._record import Benchmark, Box, Noise, Source, Specification, System

_REGISTRY: dict[str, Callable[[], Benchmark]] = {
    "acc2d_l4dc": acc2d_l4dc.benchmark,
    "acc3d_adhs": acc3d_adhs.benchmark,
    "acc3d_tac": acc3d_tac.benchmark,
    "lorenz_tac": lorenz_tac.benchmark,
    "scalar_map_tac": scalar_maps.benchmark_tac,
    "scalar_map_thesis": scalar_maps.benchmark_thesis,
}


def ids(tag: str | None = None) -> list[str]:
    """IDs of all entries, or of those carrying ``tag``, sorted."""
    if tag is None:
        return sorted(_REGISTRY)
    return sorted(k for k, make in _REGISTRY.items() if tag in make().tags)


def get(benchmark_id: str) -> Benchmark:
    """The entry ``benchmark_id`` (a new record on each call)."""
    try:
        return _REGISTRY[benchmark_id]()
    except KeyError:
        raise KeyError(f"unknown benchmark {benchmark_id!r}; known: {ids()}") from None


def all_benchmarks() -> list[Benchmark]:
    """Every entry, in the order of :func:`ids`."""
    return [get(k) for k in ids()]


__all__ = [
    "Benchmark",
    "Box",
    "Noise",
    "Source",
    "Specification",
    "System",
    "all_benchmarks",
    "get",
    "ids",
]
