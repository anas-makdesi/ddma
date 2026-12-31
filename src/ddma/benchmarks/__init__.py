"""Benchmark suite: systems from the literature with their sets, noise and specification.

Each entry is a :class:`Benchmark` record built by a module ``ddma.benchmarks.<id>`` and
cites its source down to the equation (keys of ``docs/references.bib``). The entries and
their IDs follow the benchmark catalogue of the ddma research programme; roadmap items M0.3
(this skeleton) and M0.5 (further deterministic entries, including continuous-time ones that
give the vector field).

>>> from ddma import benchmarks
>>> b = benchmarks.get("lorenz_tac")
>>> b.system.n_x, b.source.key
(3, 'makdesi2024datadriven')
>>> benchmarks.ids(tag="linear")
['dcdc_boost', 'thermal_two_zone']
"""

from collections.abc import Callable

from . import (
    acc2d_l4dc,
    acc3d_adhs,
    acc3d_tac,
    acc_force_ifac,
    arch_linear,
    bistable_switch,
    building_control,
    car_parking,
    circular_rooms,
    consensus_network,
    dc_motor,
    dcdc_boost,
    embedding_examples,
    gene_regulation,
    gmdp_network,
    jump_linear,
    lavaei_frazzoli,
    linear_network,
    lorenz_tac,
    marine_vessel,
    mountain_car,
    office_building,
    pendulum_janssens,
    polynomial_samari,
    random_linear,
    random_motion_zamani,
    reactor_cascade,
    ring_samari,
    road_girard,
    scalar_maps,
    sirs_epidemic,
    six_state_samari,
    switched_jackson,
    thermal_two_zone,
    traffic_ring,
    unicycle_mpc,
    vehicle_maze,
    vehicle_saoud,
)
from ._record import (
    Benchmark,
    Box,
    FiniteSet,
    Noise,
    Source,
    Specification,
    System,
    register_spec_kind,
    spec_kinds,
)

_REGISTRY: dict[str, Callable[[], Benchmark]] = {
    "acc2d_l4dc": acc2d_l4dc.benchmark,
    "acc3d_adhs": acc3d_adhs.benchmark,
    "acc3d_tac": acc3d_tac.benchmark,
    "acc_force_ifac": acc_force_ifac.benchmark,
    **arch_linear.ENTRIES,
    "bistable_switch_dutreix": bistable_switch.benchmark,
    **building_control.ENTRIES,
    "car_parking_1d": car_parking.benchmark_1d,
    "car_parking_2d": car_parking.benchmark_2d,
    "chain_automaton_julius": jump_linear.benchmark_chain_automaton,
    "consensus_network_zamani": consensus_network.benchmark,
    "dc_motor_pola": dc_motor.benchmark,
    "dc_motor_zamani": random_motion_zamani.benchmark_dc_motor,
    "dcdc_boost": dcdc_boost.benchmark,
    "double_integrators_ghasemi": linear_network.benchmark,
    "gene_regulation_soudjani": gene_regulation.benchmark,
    "gmdp_network_lavaei": gmdp_network.benchmark_nonlinear,
    "gmdp_network_lavaei_linear": gmdp_network.benchmark_linear,
    "jump_linear_julius": jump_linear.benchmark_jump_linear,
    "lorenz_tac": lorenz_tac.benchmark,
    "marine_vessel": marine_vessel.benchmark,
    "mountain_car": mountain_car.benchmark,
    "office_building_haesaert": office_building.benchmark_office,
    "pendulum_janssens": pendulum_janssens.benchmark,
    "polynomial_samari": polynomial_samari.benchmark_safety,
    "polynomial_samari_reach": polynomial_samari.benchmark_reach,
    "dc_motor_lavaei": lavaei_frazzoli.benchmark_dc_motor,
    "jet_engine_lavaei": lavaei_frazzoli.benchmark_jet_engine,
    "jet_engine_random_lavaei": lavaei_frazzoli.benchmark_jet_engine_random,
    "pendulum_zamani": random_motion_zamani.benchmark_pendulum,
    "lotka_volterra_2d": embedding_examples.benchmark_lotka_volterra,
    "lotka_volterra_2d_euler": embedding_examples.benchmark_lotka_volterra_euler,
    "nonlinear_ring_samari": ring_samari.benchmark,
    "nonlinear_chain_10d": embedding_examples.benchmark_chain,
    "nonlinear_chain_10d_open": embedding_examples.benchmark_chain_open,
    "random_linear_lahijanian": random_linear.benchmark,
    "random_switched_jackson": switched_jackson.benchmark,
    "random_switched_lahijanian": random_linear.benchmark_switched,
    "reactor_cascade_1": reactor_cascade.benchmark,
    "road_girard": road_girard.benchmark,
    "rooms3_swikir": circular_rooms.benchmark,
    "sirs_epidemic": sirs_epidemic.benchmark,
    "six_state_samari": six_state_samari.benchmark,
    "scalar_map_tac": scalar_maps.benchmark_tac,
    "scalar_map_thesis": scalar_maps.benchmark_thesis,
    "thermal_two_zone": thermal_two_zone.benchmark,
    "thermal_two_zone_read": thermal_two_zone.benchmark_read,
    "traffic_ring_saoud": traffic_ring.benchmark,
    "two_zone_heating_haesaert": office_building.benchmark_zones,
    "unicycle_mpc_online": unicycle_mpc.benchmark_online,
    "unicycle_mpc_safe": unicycle_mpc.benchmark_safe,
    "vehicle3d_ct_saoud": vehicle_saoud.benchmark_3d,
    "vehicle_patrol_reissig": vehicle_maze.benchmark_patrol,
    "vehicle_reach_ajeleye": vehicle_maze.benchmark_ajeleye,
    "vehicle_reach_kazemi": vehicle_maze.benchmark_kazemi,
    "vehicle_reach_course": vehicle_maze.benchmark_course,
    "vehicle_ct_saoud": vehicle_saoud.benchmark_2d,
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
    "FiniteSet",
    "Noise",
    "Source",
    "Specification",
    "System",
    "all_benchmarks",
    "get",
    "ids",
    "register_spec_kind",
    "spec_kinds",
]
