"""Comparison harness (roadmap M0.6): registry, runner, shared metrics, built-in methods."""

import json
from dataclasses import replace

import numpy as np
import pytest

from ddma import benchmarks
from ddma import comparison as cmp
from ddma.comparison import _tasks
from ddma.core import Box as core_box
from ddma.core import is_discrete_time


@pytest.fixture(scope="module")
def quick():
    """The quick comparison of all built-in methods on all entries (CI size), the entries
    in parallel processes (one per core)."""
    return cmp.compare(workers=0)


def test_builtin_methods_registered():
    names = {m.name for m in cmp.methods()}
    for expected in (
        "ddma.minimal_simulating_map",
        "ddma.partitioned_simulating_map",
        "ddma.growth_map",
        "ddma.symbolic.monotone",
        "ddma.symbolic.bounded_derivatives",
        "ddma.monotone_envelope",
        "ddma.embedding_envelope",
    ):
        assert expected in names
    assert {
        f"ddma.bounded_derivatives.{m}"
        for m in ("two_matrix", "all_matrix", "lin_mono", "growth", "lin_growth")
    } <= names
    for m in cmp.methods():
        assert m.task in cmp.tasks()
        assert m.sources, f"{m.name} cites no source"
        for c in m.sources:
            assert c.key and c.location


def test_every_builtin_cites_keys_of_the_bibliography():
    from pathlib import Path

    bib = (Path(__file__).resolve().parents[1] / "docs" / "references.bib").read_text()
    for m in cmp.methods():
        for c in m.sources:
            assert "{" + c.key + "," in bib, c.key


def test_quick_comparison_runs_without_errors(quick):
    errors = [r for r in quick.runs if r.status == "error"]
    assert not errors, errors[0].message
    # every method that applies somewhere ran, and the expected pairs are covered
    ok = {(r.method, r.benchmark) for r in quick.ok()}
    assert ("ddma.partitioned_simulating_map", "scalar_map_tac") in ok
    assert ("ddma.bounded_derivatives.lin_growth", "scalar_map_thesis") in ok
    assert ("ddma.symbolic.monotone", "acc2d_l4dc") in ok
    assert ("ddma.symbolic.bounded_derivatives", "lorenz_tac") in ok
    assert ("ddma.embedding_envelope", "lorenz_tac") in ok
    for r in quick.runs:
        if r.status == "not_applicable":
            assert r.message


def test_models_are_sound_and_metrics_consistent(quick):
    runs = quick.ok("model")
    assert runs
    for r in runs:
        m = r.metrics
        assert m["soundness_rate"] == 1.0, r.method
        if r.guarantee.kind == "deterministic":
            assert m.get("soundness_rate_vertices", 1.0) == 1.0, r.method
        assert 0 <= m["bounded_fraction"] <= 1
        # the value set of a sound model contains f(z) + W, so its volume is >= vol(W)
        assert m["mu"] >= 1.0 - 1e-12, r.method
        assert m["runtime_s"] >= 0 and m["n_samples"] > 0
        assert r.guarantee.claim == "model_containment" and r.guarantee.kind == "deterministic"


def test_lp_final_step_is_never_looser(quick):
    # thesis Sec. 3.1: approaches 3 and 5 tighten approaches 2 and 4 with a linear program
    for b in ("scalar_map_tac", "scalar_map_thesis"):
        mu = {
            r.method.split(".")[-1]: r.metrics["mu"]
            for r in quick.ok("model")
            if r.benchmark == b and r.method.startswith("ddma.bounded_derivatives.")
        }
        assert mu["lin_growth"] <= mu["growth"] + 1e-12
        assert mu["lin_mono"] <= mu["all_matrix"] + 1e-12


#: Built-in runs of the quick preset that certify an empty set (M1 review, H2): the
#: embedding envelope finds no invariant box on these entries (not yet investigated).
KNOWN_EMPTY = {
    # Samari, Nejati and Lavaei 2026: agents that do not forget their state by themselves (a
    # position that adds up a speed), or with neighbours that move them by the size of X
    ("ddma.sampled_network.safety", "acc2d_l4dc"),
    ("ddma.sampled_network.safety", "jet_engine_lavaei"),
    ("ddma.sampled_network.safety", "lotka_volterra_2d"),
    ("ddma.sampled_network.safety", "polynomial_samari"),
    ("ddma.sampled_network.safety", "rooms3_swikir"),
    # the ring of ten agents: 2,000 points in 20 dimensions
    ("ddma.embedding_envelope", "nonlinear_ring_samari"),
    # Samari et al. 2025 on the quick grid (20 cells per axis): not investigated further, except
    # that the two sampled bisimulations have a precision above the diameter of the state set
    ("ddma.embedding_envelope", "polynomial_samari"),
    ("ddma.latent_abstraction.safety", "polynomial_samari"),
    ("ddma.neural_constant.safety", "polynomial_samari"),
    ("ddma.sampled_bisimulation.grid.safety", "polynomial_samari"),
    ("ddma.sampled_bisimulation.iid.safety", "polynomial_samari"),
    ("ddma.embedding_envelope", "acc2d_l4dc"),
    ("ddma.embedding_envelope", "lorenz_tac"),
    ("ddma.embedding_envelope", "lotka_volterra_2d"),
    # with a constant input the coupled integrators drift away under the disturbance
    ("ddma.embedding_envelope", "double_integrators_ghasemi"),
    ("ddma.embedding_envelope", "thermal_two_zone"),
    # the growth-bound reach box spans many cells of the quick grid (Lipschitz constants in the
    # infinity norm): no winning cell with the leader in [5, 15] m/s
    ("ddma.symbolic.growth_bound", "vehicle_ct_saoud"),
    ("ddma.symbolic.growth_bound.paper_bias", "vehicle_ct_saoud"),
    # the switched boost converter (two modes as the finite input set): its modes contract
    # very weakly (factor 0.993 per period) and the quick grid of 20 x 20 cells of a
    # 0.4 x 0.1 safe set wins no cell (ddma.jacobian_image.safety wins 32 % at 200 cells per
    # axis; the switched lattice method 34 % with about 1e6 points)
    ("ddma.embedding.jacobian", "dcdc_boost"),
    ("ddma.interval_reachability.dt_mixed_monotone", "dcdc_boost"),
    ("ddma.jacobian_image.safety", "dcdc_boost"),
    ("ddma.network_compression.safety", "dcdc_boost"),
    ("ddma.memoryless_concretization.safety", "dcdc_boost"),  # two modes: no feedback possible
    ("ddma.mixed_monotone.sign_stable", "dcdc_boost"),
    ("ddma.modular_abstraction.safety", "dcdc_boost"),
    ("ddma.multilayer.lazy_safety", "dcdc_boost"),  # 33 % at 200 cells per axis
    # the DC motor of Pola and Tabuada 2009 (batch H3): the sampled lattice's Perron scale
    # (0.006, 1) leaves the current axis coarse (its continuous-time version certifies 97 %);
    # the others were not investigated beyond their quick grids (20 cells, 6^2 PWA regions)
    ("ddma.embedding_envelope", "dc_motor_pola"),
    ("ddma.incremental_stability.safety", "dc_motor_pola"),
    ("ddma.linear_symbolic.safety", "dc_motor_pola"),
    ("ddma.pwa_control.safety", "dc_motor_pola"),
    ("ddma.symbolic.bounded_derivatives.estimated", "dc_motor_pola"),
    ("ddma.symbolic.monotone", "dc_motor_pola"),
    ("ddma.optimized_partition.symbolic", "dc_motor_pola"),  # nor with the best cuts
    # Alanwar et al. 2023, Alg. 1: the noise bound on the current (0.09 on a range of 0.6)
    # leaves the current row of the set of models uncertain by about 0.4 per entry (true
    # entries 0.06 to 0.22), so the one-step boxes leave the safe set; with the model known
    # (ddma.interval_reachability.dt_mixed_monotone) 98 % is certified
    ("ddma.matrix_zonotope.lti.safety", "dc_motor_pola"),
    # Farjadnia et al. 2024: the current must stay above 0.05 and the tube needs 0.12 on each side,
    # so the plan must rest at 0.17 or more; the largest input holds 0.168
    ("ddma.tube_predictive.safety", "dc_motor_pola"),
    # the jet engine of Lavaei and Frazzoli 2023 moves less than half a cell per step, and
    # two trajectories approach each other too slowly (or not at all): the fitted relation is
    # about as wide as the state set. The data methods need more than the quick 2,000 points
    # (ddma.symbolic.bounded_derivatives certifies 18.7 % with 10,000)
    ("ddma.embedding_envelope", "jet_engine_lavaei"),
    ("ddma.sampled_bisimulation.grid.safety", "jet_engine_lavaei"),
    ("ddma.sampled_bisimulation.iid.safety", "jet_engine_lavaei"),
    ("ddma.symbolic.bounded_derivatives", "jet_engine_lavaei"),
    ("ddma.symbolic.bounded_derivatives.estimated", "jet_engine_lavaei"),
    ("ddma.symbolic.monotone", "jet_engine_lavaei"),
    ("ddma.optimized_partition.symbolic", "jet_engine_lavaei"),
    # no useful bisimulation function where trajectories do not approach each other in one
    # step (Lipschitz constant of the step at least 1 and no contracting quadratic function
    # on these samples): the precision is about the diameter of the state set
    *(
        (f"ddma.sampled_bisimulation.{how}.safety", entry)
        for how in ("grid", "iid")
        for entry in ("acc2d_l4dc", "dcdc_boost", "lotka_volterra_2d", "lotka_volterra_2d_euler")
    ),
    # a plain linear feedback (R-0352): a step moves the state by less than a cell of the quick
    # grid, and nothing is left; the best controller of the same grid keeps 0.187
    ("ddma.given_controller.measured_safety", "jet_engine_lavaei"),
    ("ddma.given_controller.safety", "jet_engine_lavaei"),
    # Mathiesen et al. 2025: the proven error of the quick network (32 x 32, 3000 iterations)
    # is added to the disturbance; 0.33 m on the distance (acc2d_l4dc) and 0.6 to 0.9 on the
    # Lorenz states are too much on the quick grids
    ("ddma.neural_abstraction.safety", "acc2d_l4dc"),
    ("ddma.neural_abstraction.safety", "lorenz_tac"),
    # error 0.016 against a motion of less than half a cell (0.187 without the network)
    ("ddma.neural_abstraction.safety", "jet_engine_lavaei"),
    # Abate et al. 2022: a smaller network (8 neurons), error per piece up to 1.1 (acc2d_l4dc),
    # 3.9 (lorenz_tac) and 0.08 (jet_engine_lavaei): the same three stay empty
    ("ddma.neural_regions.safety", "acc2d_l4dc"),
    ("ddma.neural_regions.safety", "lorenz_tac"),
    ("ddma.neural_regions.safety", "jet_engine_lavaei"),
    # Asarin et al. 2007: a mesh of at most 1500 simplices in three dimensions is as coarse
    ("ddma.hybridization.safety", "lorenz_tac"),
    # Edwards et al. 2023, sigmoid: 16 neurons, errors 0.54, 1.0 and 0.023 on the same three
    ("ddma.neural_sigmoid.safety", "acc2d_l4dc"),
    ("ddma.neural_sigmoid.safety", "lorenz_tac"),
    ("ddma.neural_sigmoid.safety", "jet_engine_lavaei"),
    # Edwards et al. 2023, constant pieces: errors several times those of affine pieces, so
    # that only dc_motor_lavaei has a safe set
    ("ddma.neural_constant.safety", "acc2d_l4dc"),
    ("ddma.neural_constant.safety", "dc_motor_pola"),
    ("ddma.neural_constant.safety", "jet_engine_lavaei"),
    ("ddma.neural_constant.safety", "lorenz_tac"),
    ("ddma.neural_constant.safety", "lotka_volterra_2d"),
    ("ddma.neural_constant.safety", "lotka_volterra_2d_euler"),
    ("ddma.neural_constant.safety", "thermal_two_zone"),
    # Yang et al. 2024: the network of ddma.neural_abstraction on cells that are small where runs
    # are dense: the same three, and dc_motor_pola, whose safe set is decided near the edge of X,
    # where few runs go and the cells are large (0.982 with as many equal cells)
    ("ddma.network_transitions.safety", "acc2d_l4dc"),
    ("ddma.network_transitions.safety", "lorenz_tac"),
    ("ddma.network_transitions.safety", "jet_engine_lavaei"),
    ("ddma.network_transitions.safety", "dc_motor_pola"),
    # Reed et al. 2025: one latent coordinate for two states (two for three); the hidden one
    # moves the latent point by more than the safe set allows
    ("ddma.latent_abstraction.safety", "acc2d_l4dc"),
    ("ddma.latent_abstraction.safety", "dcdc_boost"),
    ("ddma.latent_abstraction.safety", "jet_engine_lavaei"),
    # one step moves the state by much less than a cell of the quick grid, so any error in a
    # map that is learned as a whole is too much
    ("ddma.gp_verification.safety", "jet_engine_lavaei"),
    ("ddma.latent_abstraction.safety", "lorenz_tac"),
    # 8 cells per axis and three input points per room: too few for these methods
    ("ddma.embedding_envelope", "rooms3_swikir"),
    ("ddma.incremental_stability.safety", "rooms3_swikir"),
    ("ddma.latent_abstraction.safety", "rooms3_swikir"),
    ("ddma.neural_constant.safety", "rooms3_swikir"),
    ("ddma.sampled_bisimulation.grid.safety", "rooms3_swikir"),
    ("ddma.sampled_bisimulation.iid.safety", "rooms3_swikir"),
    ("ddma.symbolic.monotone", "rooms3_swikir"),
    ("ddma.optimized_partition.symbolic", "rooms3_swikir"),
    # the parts depend on each other too strongly for one box per part (Swikir and Zamani
    # 2019), and the grids of the other two are very coarse in four dimensions
    ("ddma.incremental_stability.safety", "traffic_ring_saoud"),
    ("ddma.latent_abstraction.safety", "traffic_ring_saoud"),
    ("ddma.small_gain.safety", "traffic_ring_saoud"),
}

#: ok runs per built-in method in the quick preset (M1 review, H9): a change that drops
#: coverage must update this table on purpose.
OK_RUNS = {
    "ddma.bounded_derivatives.all_matrix": 2,
    "ddma.bounded_derivatives.growth": 2,
    "ddma.bounded_derivatives.lin_growth": 2,
    "ddma.bounded_derivatives.lin_mono": 2,
    "ddma.bounded_derivatives.two_matrix": 2,
    "ddma.growth_map": 2,
    "ddma.optimized_partition.map": 1,
    "ddma.optimized_partition.symbolic": 7,
    "ddma.minimal_simulating_map": 1,
    "ddma.partitioned_simulating_map": 1,
    "ddma.symbolic.monotone": 7,
    # model track; the three entries with a sign-stable state Jacobian (Prop. 1)
    "ddma.mixed_monotone.sign_stable": 9,
    # model track (thesis Ch. 3 with the map known): the two maps; the five bounded safety
    # entries with Jacobian bounds (not vehicle_ct_saoud: unbounded safe set); the three
    # vehicle reach entries (vacuous on the quick grids, as flow_bound)
    "ddma.jacobian_image.points": 2,
    "ddma.jacobian_image.lp": 2,
    "ddma.jacobian_image.safety": 12,
    # Meyer et al. 2018, overlapping subsystems: the entries with two inputs or more and Jacobian
    # bounds in the inputs, also the chains with ten states and the network of Ghasemi et al. 2020
    "ddma.overlapping.safety": 9,
    # Samari et al. 2025: exact data from polynomial entries without disturbance
    "ddma.data_interface.safety": 5,
    "ddma.data_interface.reach": 1,
    "ddma.incremental_stability.safety": 5,
    "ddma.linear_symbolic.safety": 3,
    # one ellipsoid with one linear feedback (R-0308): linear entries with 0 inside the sets
    "ddma.invariant_ellipsoids.safety": 3,
    # one ellipsoid per part (R-0331): double_integrators_ghasemi declares its parts and inputs
    "ddma.network_certificates.safety": 1,
    # one box cut into pieces with one input each (R-0394): entries in discrete time with slope
    # bounds and box inputs whose equations run on CasADi symbols
    "ddma.monotone_mpc.kept_box": 10,
    # one tanh network with a linear feedback (R-0337): acc2d_l4dc, dc_motor_lavaei,
    # jet_engine_lavaei, both lotka_volterra_2d
    "ddma.neural_certificates.safety": 5,
    # yardstick, a linear feedback with limits on the common grid (R-0352): bounded safe boxes
    # with Jacobian bounds and a feedback from the slopes in the middle
    "ddma.given_controller.safety": 10,
    # the same yardstick from the shared transitions (R-0260), on the same entries
    "ddma.given_controller.measured_safety": 10,
    # one ellipsoid from noisy data (R-0316): polynomial_samari, lorenz_tac
    "ddma.polynomial_certificates.safety": 2,
    # one ellipsoid from single steps and slope limits (R-0319): dc_motor_lavaei,
    # polynomial_samari, thermal_two_zone
    "ddma.sampled_certificates.safety": 3,
    "ddma.pwa_control.safety": 3,
    # model track: switched entries with affine modes (dcdc_boost, sampled)
    "ddma.switched_symbolic.safety": 1,
    # the same setting without a grid (Girard and Gössler 2020): road_girard only, the modes
    # of dcdc_boost forget their start state too slowly
    "ddma.adaptive_sequences.safety": 1,
    # the same entry in the source's continuous-time setting (batch H3)
    "ddma.switched_symbolic.safety.continuous": 1,
    # the same entry, for switches that come late (Kido et al. 2018)
    "ddma.late_switches.safety": 1,
    # the DC motor of Pola and Tabuada 2009 in continuous time (batch H3)
    "ddma.linear_symbolic.safety.continuous": 1,
    # multi-layered safety (Hsu et al. 2018): entries with a growth bound and a bounded safe
    # box (dcdc_boost, empty on the quick grid; dc_motor_pola)
    "ddma.multilayer.lazy_safety": 2,
    # reach-avoid on switched entries with affine modes: none shipped yet
    # (tests/test_switched_symbolic.py runs it on a test entry)
    "ddma.switched_symbolic.reach": 0,
    "ddma.incremental_stability.reach": 0,
    "ddma.linear_symbolic.reach": 0,
    "ddma.jacobian_image.reach": 5,
    # model track, the three vehicle reach entries (vacuous on the quick grids, as flow_bound)
    "ddma.forward_complete.reach": 6,
    # model track, reach entries without disturbance: marine_vessel (vacuous), pendulum_janssens
    "ddma.networked.reach": 3,
    "ddma.symbolic.bounded_derivatives": 11,
    "ddma.symbolic.bounded_derivatives.estimated": 11,
    "ddma.embedding_envelope": 14,
    # model track (immrax embedding systems): the five bounded safety entries
    "ddma.embedding.natural": 10,
    "ddma.embedding.jacobian": 12,
    # model track (TIRA / Meyer-Devonport-Arcak 2021): DT mixed monotonicity from the
    # entry's Jacobian bounds on the five bounded safety entries; CT mixed monotonicity on
    # the small course only, global and local Jacobian bounds (the maze grids exceed the
    # quick pair limit; vacuous, as flow_bound; tests/test_interval_reachability.py runs
    # the local one on a finer grid)
    "ddma.interval_reachability.dt_mixed_monotone": 12,
    "ddma.interval_reachability.ct_mixed_monotone.reach": 1,
    "ddma.interval_reachability.ct_mixed_monotone.local.reach": 1,
    # merged symmetric cells (Sibai et al. 2024): bicycle entries, same pair limit
    "ddma.merged_symmetry.reach": 1,
    "ddma.monotone_envelope": 1,
    # model track (Ivanova et al. 2022): lower-closed specifications only (vehicle_ct_saoud)
    "ddma.lazy_monotone.safety": 1,
    # model track (Saoud et al. 2026, complete pair): the same entry; yes set equal to the
    # lazy method's (both are the upper-sparse abstraction)
    # model track (Saoud and Arcak 2023): the largest set by bisection, same entry
    # Makdesi, Zamani and Jafarpour 2026: the training takes minutes, so it runs on request only
    "ddma.monotone_hierarchy.barrier": 0,
    "ddma.monotone_invariants.largest": 1,
    "ddma.sparse_monotone.pair": 1,
    "ddma.sparse_monotone.lazy_lower": 1,
    # outside tools (CORA, JuliaReach): one tool problem per (cell, input) pair, so every quick
    # grid exceeds their pair limit (and CI has no MATLAB or Julia); the workflow
    # outside-tools.yml runs them on a small grid (tests/test_reach_tools.py)
    "ddma.reach_tools.cora.reach": 0,
    "ddma.reach_tools.juliareach.reach": 0,
    "ddma.reach_tools.cora.zonotope.reach": 0,
    "ddma.reach_tools.juliareach.zonotope.reach": 0,
    # grid-free tubes on the verification entries: the tools are missing in the main CI;
    # outside-tools.yml runs them (reproductions/archcomp_linear_tubes.py)
    "ddma.reach_tools.cora.tube": 0,
    "ddma.reach_tools.juliareach.tube": 0,
    # SCOTS's own abstraction: its drivers exist only in outside-tools-scots.yml (there 3
    # reach-avoid and 2 safety runs; tests/test_scots.py)
    "ddma.abstraction_tools.scots.reach": 0,
    "ddma.abstraction_tools.scots.safety": 0,
    # vehicle_ct_saoud only, where the set is empty (see KNOWN_EMPTY;
    # tests/test_comparison_sampled.py has a run on a test entry)
    "ddma.symbolic.growth_bound": 1,
    "ddma.symbolic.growth_bound.paper_bias": 1,
    # the two maze entries and the small course; the quick preset's coarse grids win no
    # state (vacuous runs), tests/test_comparison_reach.py runs it on a small test entry
    "ddma.symbolic.flow_bound": 6,
    # multi-layered (Hsu et al. 2018), same three entries; the quick grids have odd cell
    # counts, so one layer (tests/test_multilayer.py runs three layers)
    # (+1 each for the reach methods above and below: pendulum_janssens, vacuous on the quick
    # grid, batch H3 part 2)
    "ddma.multilayer.lazy_reach": 6,
    # steps of different length (Janssens et al. 2025): entries with a Lipschitz matrix of the
    # vector field (the three vehicle reach entries, vacuous on the quick grids, and the
    # pendulum of the source, also vacuous on the quick grid)
    "ddma.durations.reach": 6,
    # steps that end at an event (Ding et al. 2023): the same entries without the two mazes
    # (too many combinations); +1 for the reach methods around it: sirs_epidemic
    "ddma.event_steps.reach": 4,
    # optimized cell shapes (Weber et al. 2017): flow_bound with the optimised aspect ratio,
    # same three entries (componentwise growth bound affine in r)
    "ddma.cell_shape.flow_bound": 6,
    # the data-driven reach methods run on the small course only in the quick preset (the
    # maze grids exceed their pair limits; Ajeleye's exceeds it on the course too)
    "ddma.symbolic.growth_bound.reach": 0,
    # with the grid optimisation of Ajeleye et al. (Eq. (16)): same pair limit
    "ddma.symbolic.growth_bound.reach.optimised_grid": 0,
    "ddma.symbolic.scenario_growth.reach": 1,
    # right for most states only (Devonport et al. 2021): marine_vessel (+1 on this entry for
    # the reach methods above and below) and pendulum_janssens
    # (+1 on mountain_car, also for the estimated bounded-derivative methods below)
    "ddma.pac_abstraction.reach": 5,
    # right for most starts only (Coppola et al. 2026): mountain_car (on
    # pendulum_janssens the quick runs prove nothing outside the target)
    "ddma.random_exploration.reach": 1,
    "ddma.symbolic.bounded_derivatives.reach": 3,
    "ddma.symbolic.bounded_derivatives.estimated.reach": 6,
    # other bound estimators (ddma.methods.bound_estimators), same course run
    "ddma.symbolic.bounded_derivatives.estimated.jacobian_box.reach": 4,
    "ddma.symbolic.bounded_derivatives.estimated.max_slope.reach": 4,
    "ddma.symbolic.bounded_derivatives.estimated.evt.reach": 4,
    "ddma.symbolic.bounded_derivatives.estimated.cells.reach": 6,
    "ddma.symbolic.bounded_derivatives.estimated.local_w.cells.reach": 6,
    # model-reduction track, output verification on the four ARCH-COMP instances
    "ddma.reachability.exact_linear_range": 4,
    **{
        f"ddma.reduction.balanced_truncation.k{k}{s}": 4
        for k in (10, 20, 30, 40)
        for s in ("", ".horizon")
    },
    # approximate bisimulation by projection (Girard and Pappas 2007), same four entries
    **{f"ddma.approximate_bisimulation.k{k}": 4 for k in (10, 20, 30, 40)},
    # model-reduction track, control through a reduced model (three building entries; the
    # methods that take two inputs also on six_state_samari)
    "ddma.data_reduced_models.free_run": 4,
    # balanced truncation from the same data (Burohman et al. 2023)
    **{f"ddma.data_balanced_truncation.plan.k{k}": 4 for k in (2, 3, 4)},
    "ddma.reduced_control.open_loop_exact": 4,
    "ddma.reduced_control.bt.k2": 3,
    "ddma.reduced_control.bt.k3": 3,
    # Kawano et al. 2020, the same synthesis on models that keep states of the plant
    **{f"ddma.dc_gain_reduction.truncate.k{k}{s}": 3 for k in (2, 3) for s in ("", ".least_error")},
    "ddma.jacobian_image.full_state.horizon": 3,
    "ddma.reduced_control.measured_plan": 4,
    "ddma.reduced_control.bt.k2.measured": 6,
    "ddma.reduced_control.bt.k3.measured": 6,
    # Girard-Pappas 2009 invariant-subspace abstraction with the measuring interface
    "ddma.hierarchical_control.invariant.k2.measured": 5,
    "ddma.hierarchical_control.invariant.k3.measured": 5,
    # batch H2: controllers that read the state with an error (entries with sets["V"]); the
    # reduced model of order 1 also on the exact entries
    "ddma.reduced_control.bt.k1.measured": 7,
    "ddma.measured.reading_cells.horizon": 3,
    "ddma.knowledge.horizon": 1,
    "ddma.late_readings.knowledge.horizon": 1,
    # Zamani-Arcak 2018 compositional aggregation (the nine-integrator network)
    "ddma.compositional.aggregation.reach": 1,
    # Ghasemi et al. 2020, linear entries with bounded boxes: dc_motor_lavaei, dc_motor_pola
    # (sampled), thermal_two_zone, the network of two double integrators
    "ddma.contract_search.safety": 4,
    # Makdesi's monotone abstraction in a frame: entries that declare an order cone
    "ddma.frame.monotone": 1,
    # Alanwar et al. 2023, linear entries with a noise box: the two building entries (output
    # verification), dc_motor_pola (empty, see KNOWN_EMPTY) and thermal_two_zone (safety)
    "ddma.matrix_zonotope.lti": 2,
    "ddma.matrix_zonotope.lti.safety": 4,
    "ddma.matrix_zonotope.lti.constrained.safety": 4,
    # Farjadnia et al. 2024: those with two or three states
    "ddma.tube_predictive.safety": 3,
    # Luetzow et al. 2026: the same four safety entries, no noise bound used
    "ddma.conformance.lti.safety": 4,
    # Lavaei and Frazzoli 2023: bounded safety entries without disturbance and with Jacobian
    # bounds, up to three states (non-empty on its DC motor only, see KNOWN_EMPTY)
    "ddma.sampled_bisimulation.grid.safety": 8,
    "ddma.sampled_bisimulation.iid.safety": 8,
    # Samari, Nejati and Lavaei 2026: bounded safety entries without disturbance, with Jacobian
    # bounds, whose states split into agents that share no input
    "ddma.sampled_network.safety": 10,
    # Alanwar et al. 2023, Alg. 5: the polynomial entries with a declared degree (the two
    # Lotka-Volterra entries, acc2d_l4dc, lorenz_tac)
    "ddma.matrix_zonotope.polynomial.safety": 5,
    "ddma.matrix_zonotope.polynomial.mean_value.safety": 5,
    # Mathiesen et al. 2025, a certified network in place of the known map: the two maps;
    # the entries of ddma.jacobian_image.safety with an input box (not dcdc_boost)
    "ddma.neural_abstraction.map": 2,
    "ddma.neural_abstraction.safety": 10,
    # Majumdar et al. 2023, a network that stores the abstraction of ddma.jacobian_image:
    # the entries of ddma.jacobian_image.safety and .reach
    "ddma.network_compression.safety": 12,
    "ddma.network_compression.reach": 5,
    # Abate et al. 2022, the linear pieces of a smaller network: the same entries
    "ddma.neural_constant.map": 2,
    "ddma.neural_constant.safety": 10,
    "ddma.hybridization.map": 2,
    "ddma.hybridization.safety": 10,
    "ddma.neural_regions.map": 2,
    "ddma.neural_regions.safety": 10,
    "ddma.neural_sigmoid.map": 2,
    "ddma.neural_sigmoid.safety": 10,
    # Yang et al. 2024, cells from sampled runs for the same network: the same entries
    "ddma.network_transitions.safety": 10,
    # Hashimoto et al. 2022: the entries with a declared affine part (acc2d_l4dc,
    # jet_engine_lavaei)
    "ddma.gp_abstraction.safety": 2,
    # Skovbekk et al. 2025: the entries with a declared bound on the whole map (the same two)
    "ddma.gp_verification.safety": 2,
    # Reed et al. 2025, cells of a learned latent space: the entries of ddma.jacobian_image.safety
    "ddma.latent_abstraction.safety": 12,
    # Calbert et al. 2024, local feedbacks as inputs: the entries of ddma.jacobian_image
    "ddma.memoryless_concretization.safety": 12,
    "ddma.memoryless_concretization.reach": 5,
    # Kim, Arcak and Zamani 2018, one module per state: the entries of ddma.jacobian_image
    "ddma.modular_abstraction.safety": 12,
    "ddma.modular_abstraction.reach": 5,
    # networks (+1 or +2 above for the entries rooms3_swikir and traffic_ring_saoud)
    # Swikir and Zamani 2019: entries with Jacobian bounds, at least two groups of states that
    # share no input, and gains below 1: dc_motor_lavaei, the two chains, thermal_two_zone, and
    # the two networks
    "ddma.small_gain.safety": 7,
    # Saoud et al. 2021: entries with Jacobian bounds whose inputs move one state each, if the
    # grid of the whole state is small
    "ddma.approximate_composition.safety": 10,
    # online_control task (ADHS 2024 unicycle, one lap in the quick preset)
    "ddma.compatible_mpc": 1,
    "ddma.compatible_mpc.frozen": 1,
}


def test_ok_runs_per_method(quick):
    try:
        import scipy  # noqa: F401
    except ImportError:
        pytest.skip("the estimated method needs SciPy")
    builtin = {r.method for r in quick.runs if r.method.startswith("ddma.")}
    assert builtin == set(OK_RUNS)
    for name, n in OK_RUNS.items():
        assert len([r for r in quick.ok() if r.method == name]) == n, name


#: Methods not yet on the record contract (core change 2): they state "pending" as the
#: reason for having no record. The list may only shrink; a method that now gives its
#: record must leave it (the test below fails otherwise).
PENDING_RECORDS: frozenset = frozenset()  # every method gives its record now

#: Methods with no ok run in the quick comparison; their records are checked where they run
#: (tests/test_comparison_reach_growth.py, tests/test_reach_tools.py,
#: tests/test_verification_tools.py, tests/test_switched_symbolic.py,
#: tests/test_tracking_controllers.py, tests/test_monotone_hierarchy.py).
RECORDS_CHECKED_ELSEWHERE = frozenset(
    {
        "ddma.symbolic.growth_bound.reach",
        "ddma.symbolic.growth_bound.reach.optimised_grid",
        "ddma.switched_symbolic.reach",
        "ddma.incremental_stability.reach",
        "ddma.linear_symbolic.reach",
        "ddma.monotone_hierarchy.barrier",  # trains for minutes: only with its option
        *(
            f"ddma.reach_tools.{t}.{k}"
            for t in ("cora", "juliareach")
            for k in ("reach", "zonotope.reach", "tube")
        ),
        # SCOTS runs only where its drivers are built (outside-tools-scots workflow;
        # records checked in tests/test_scots.py)
        "ddma.abstraction_tools.scots.reach",
        "ddma.abstraction_tools.scots.safety",
    }  # fmt: skip
)


def test_every_method_gives_its_record(quick):
    """Registry-wide check of the system-in, record-out contract (core change 2): every ok
    run of every registered method carries its record (an Abstraction, a family of them, or
    a NoRecord with a reason), and only the methods listed as pending say "pending"."""
    seen = set()
    for r in quick.ok():
        assert r.record is not None, f"{r.method} on {r.benchmark} gave no record"
        seen.add(r.method)
        if r.record.full:
            assert r.record.relations and r.record.methods
        elif r.record.kind == "pending":
            assert r.method in PENDING_RECORDS, f"{r.method} is pending but not listed"
        else:
            assert r.record.reason
    for name in PENDING_RECORDS:
        kinds = {r.record.kind for r in quick.ok() if r.method == name}
        assert kinds == {"pending"}, f"{name} gives its record now: remove it from the list"
    registered = {m.name for m in cmp.methods() if m.name.startswith("ddma.")}
    # with the SCOTS drivers built (DDMA_SCOTS_BIN) the SCOTS methods run here too
    scots_methods = {m for m in RECORDS_CHECKED_ELSEWHERE if ".scots." in m}
    assert registered - seen == RECORDS_CHECKED_ELSEWHERE - (seen & scots_methods)


def test_records_of_model_methods_have_the_entry_as_concrete_system():
    """On the model track the concrete side of a grid record is the entry's sampled system
    restricted to the grid's box (the builder takes the system, not a bare function)."""
    from ddma.comparison._core import Context, _run_method, default_budget

    b = cmp.sampled_entry(benchmarks.get("vehicle_reach_course"))
    run, out = _run_method(
        cmp.get_method("ddma.symbolic.flow_bound"), Context(b, default_budget(b.id)), True
    )
    rec = out.record
    assert rec.relation.kind == "feedback_refinement" and rec.method.name == "ddma.symbolic"
    sys_ = b.system
    assert rec.concrete.dynamics is sys_.dynamics and rec.concrete.time == sys_.time
    X = b.sets["X"]
    assert np.array_equal(rec.concrete.state_space.lo, X.lo)
    assert np.array_equal(rec.concrete.state_space.hi, X.hi)
    assert run.record.describe() == "abstraction record (feedback_refinement)"


def test_invariant_sets_pass_the_one_step_check(quick):
    runs = quick.ok("invariant_set")
    assert runs
    for r in runs:
        m = r.metrics
        assert 0 <= m["safe_set_fraction"] <= 1
        if m["safe_set_fraction"] > 0:
            assert m["invariance_violation_rate"] == 0.0, r.method
            assert m.get("invariance_violation_rate_boundary", 0.0) == 0.0, r.method
            if r.guarantee.kind == "deterministic":
                assert m.get("invariance_violation_rate_vertices", 0.0) == 0.0, r.method
                assert m.get("invariance_violation_rate_boundary_vertices", 0.0) == 0.0
                assert m.get("disturbance_margin", np.inf) > 1, r.method
        assert r.refuted is None, (r.method, r.benchmark, r.refuted)
    # empty sets are labelled vacuous; only the known ones may be empty (M1 review, H2)
    empty = {(r.method, r.benchmark) for r in runs if r.vacuous}
    assert empty <= KNOWN_EMPTY, empty - KNOWN_EMPTY
    for r in runs:
        assert (r.vacuous == "no test point in the set") == (r.metrics["safe_set_fraction"] == 0)
    sym = [
        r
        for r in runs
        if r.method == "ddma.symbolic.bounded_derivatives"
        and (r.method, r.benchmark) not in KNOWN_EMPTY
    ]
    assert all(r.metrics["safe_set_fraction"] > 0.1 for r in sym)
    for r in sym:
        assert r.metrics["n_abstract_states"] > 0 and r.metrics["n_transitions"] > 0
        assert r.guarantee.relation == "alternating_simulation"
    est = [r for r in runs if r.method == "ddma.symbolic.bounded_derivatives.estimated"]
    assert all(r.guarantee.kind == "conditional" for r in est)
    try:
        import scipy  # noqa: F401

        assert est
    except ImportError:
        pass


def test_same_data_for_every_method():
    b = benchmarks.get("acc2d_l4dc")
    ctx = cmp.Context(b, cmp.Budget(n_data=50, seed=3))
    a = ctx.data()
    again = cmp.Context(b, cmp.Budget(n_data=50, seed=3)).data()
    for x, y in zip(a, again):
        np.testing.assert_array_equal(x, y)
        assert not x.flags.writeable
    for x, y in zip(ctx.data(10), a):  # a smaller request is part of the shared draw
        np.testing.assert_array_equal(x, y[:10])
    assert len(ctx.data(80)[0]) == 80


def test_flips():
    assert list(cmp.flips(np.ones((2, 3)), 2)) == [1, 1, 1]
    # x1+ = x1 - a x2 + u, x2+ = x2 - a x1 - u: monotone with flips (1, -1, 1)
    assert list(cmp.flips([[1, -1, 1], [-1, 1, -1]], 2)) == [1, -1, 1]
    assert cmp.flips([[1, -1], [1, 1]], 2) is None  # x1 up in x2, x2 up in x1 needs s1 s2 = -1
    assert list(cmp.flips([[1, 0, 0], [0, 1, -1]], 2)) == [1, 1, -1]


def _contractive(signs_x2=1.0, lower_closed=False):
    """x+ = 0.5 x + 0.2 u + w on X = [-0.1, 1]^2, u in [0, 1], |w| <= 0.01; safe set
    [-0.1, 0.8]^2, inside X. X is invariant: every successor lies in [-0.06, 0.71]^2.

    With ``lower_closed``: X = (-inf, 1]^2 and safe set (-inf, 0.8]^2, as in
    [makdesi2026synthesis], Sec. 2.2 and 3; data and evaluation on X_data = [-0.1, 1]^2."""
    from ddma.benchmarks import Benchmark, Box, Source, Specification
    from ddma.core import DiscreteTimeSystem

    def f(x, u, w):
        return 0.5 * x + 0.2 * u + w

    lo = -np.inf if lower_closed else -0.1
    X, U = Box([lo, lo], [1, 1]), Box([0], [1])
    X_data = Box([-0.1, -0.1], [1, 1])
    return Benchmark(
        id="test_contractive_lc" if lower_closed else "test_contractive",
        catalogue_id="T",
        title="test",
        system=DiscreteTimeSystem(f, X, U, disturbance=Box([-0.01] * 2, [0.01] * 2)),
        sets={"X": X, "U": U, "X_data": X_data},
        spec=Specification("safety", {"safe": Box([lo, lo], [0.8, 0.8])}),
        tags={"monotone"},
        source=Source("makdesi2026synthesis", "test system"),
        setup={"data_law": "uniform"},
    )


class _InX:
    """A set restricted to the state set X of an entry."""

    def __init__(self, env, b):
        self.env, self.X = env, b.sets["X"]

    def contains(self, x):
        return np.asarray(self.env.contains(x), bool) & np.asarray(self.X.contains(x), bool)

    def safe_input(self, x):
        return self.env.safe_input(x)


def test_envelopes_certify_non_empty_sound_sets():
    b = _contractive()
    J_lo = np.array([[0.5, 0.0, 0.2], [0.0, 0.5, 0.2]])
    cmp.register_knowledge(
        b.id,
        lambda b: cmp.Knowledge(
            signs=np.ones((2, 3), int), J_lo=J_lo, J_hi=J_lo,
            w_lo=-0.01 * np.ones(2), w_hi=0.01 * np.ones(2),
        ),
    )  # fmt: skip
    # the monotone envelope needs a safe set without lower bounds (lower-closed), which a
    # safe set inside a bounded X cannot be; X here is invariant (successors >= -0.06), so
    # the lower bound -0.1 of the safe set is never reached and the envelope may drop it
    name = "test.monotone_envelope_in_X"

    @cmp.register(name, task="invariant_set", sources=[])
    def _(b, ctx):
        from ddma.methods.invariance import monotone_envelope

        X, U, Xn = ctx.data()
        S, Us = b.spec.sets["safe"], b.sets["U"]
        w = 0.01 * np.ones(2)
        env = monotone_envelope(
            X, Xn, U, -w, w, x_lo=np.full(2, -np.inf), x_hi=S.hi, u_lo=Us.lo, u_hi=Us.hi
        )
        # the envelope's part inside X is what is claimed here (X invariant); this is a
        # test of the harness, not a published result
        return cmp.Outcome(cmp.GuaranteeSummary("specification_satisfied"), _InX(env, b))

    try:
        res = cmp.compare(
            [b],
            [name, "ddma.embedding_envelope", "ddma.symbolic.monotone"],
            cmp.Budget(n_data=400, cells=10, n_test=5000, options={"n_check": 500}),
            raise_errors=True,
        )
        assert all(r.status == "ok" for r in res.runs), [r.message for r in res.runs]
        skipped = cmp.run_method("ddma.monotone_envelope", b)
        assert skipped.status == "not_applicable" and "lower-closed" in skipped.message
        for r in res.runs:
            assert r.metrics["safe_set_fraction"] > 0.05, r.method
            assert r.metrics["invariance_violation_rate"] == 0.0, r.method
            assert r.metrics["invariance_violation_rate_boundary_vertices"] == 0.0, r.method
            assert r.metrics["disturbance_margin"] > 1.0, r.method
        emb = res.filter(method="ddma.embedding_envelope").runs[0]
        assert emb.guarantee.status == "new_unproven"  # robust version: ddma's own extension
        assert res.filter(method=name).runs[0].guarantee.claim == "specification_satisfied"
        assert emb.guarantee.claim == "specification_satisfied"  # from the core record
    finally:
        cmp.unregister_knowledge(b.id)
        cmp.unregister(name)
    assert cmp.knowledge(b).signs is None


def test_monotone_envelope_runs_on_a_lower_closed_safe_set():
    # the real ddma.monotone_envelope through the harness: lower-closed X and safe set,
    # measured on the entry's bounded data box, which the method never sees
    b = _contractive(lower_closed=True)
    J_lo = np.array([[0.5, 0.0, 0.2], [0.0, 0.5, 0.2]])
    cmp.register_knowledge(
        b.id,
        lambda b: cmp.Knowledge(
            signs=np.ones((2, 3), int), J_lo=J_lo, J_hi=J_lo,
            w_lo=-0.01 * np.ones(2), w_hi=0.01 * np.ones(2),
        ),
    )  # fmt: skip
    try:
        assert _tasks.evaluation_region(b) is not None
        assert np.allclose(_tasks.evaluation_region(b).lo, -0.1)
        assert np.allclose(_tasks.evaluation_region(b).hi, 0.8)
        res = cmp.compare(
            [b],
            ["ddma.monotone_envelope", "ddma.embedding_envelope", "ddma.symbolic.monotone"],
            cmp.Budget(n_data=400, cells=10, n_test=5000, options={"n_check": 500}),
            raise_errors=True,
        )
        by = {r.method: r for r in res.runs}
        mono = by["ddma.monotone_envelope"]
        assert mono.status == "ok", mono.message
        assert mono.metrics["safe_set_fraction"] > 0.05
        assert mono.metrics["invariance_violation_rate"] == 0.0
        assert mono.metrics["invariance_violation_rate_boundary_vertices"] == 0.0
        assert mono.metrics["disturbance_margin"] > 1.0
        assert mono.guarantee.claim == "specification_satisfied"
        emb = by["ddma.embedding_envelope"]
        assert emb.status == "not_applicable" and "bounded" in emb.message
        # the grid method grids the data box and certifies the lower closure (R-0025)
        sym = by["ddma.symbolic.monotone"]
        assert sym.status == "ok", sym.message
        assert sym.metrics["safe_set_fraction"] > 0.05 and sym.refuted is None
        assert "R-0025" in sym.guarantee.results and sym.guarantee.status == "new_unproven"
    finally:
        cmp.unregister_knowledge(b.id)


class _LowerSet:
    """{x <= c} (unbounded below) with the constant input u = 1."""

    def __init__(self, c):
        self.c = c

    def contains(self, x):
        return np.all(np.atleast_2d(x) <= self.c, axis=1)

    def safe_input(self, x):
        return np.array([1.0])


def test_an_unsound_lower_set_is_caught_on_a_narrow_evaluation_box():
    # {x <= 0.3} with u = 1 is not invariant: x = 0.3 goes to 0.35 + w. The evaluation box
    # ends at 0.2, below the set's boundary; the finite bound 0.8 of the safe set is kept,
    # so the boundary is still sampled
    b = _contractive(lower_closed=True)
    b = replace(b, sets={**b.sets, "X_eval": core_box([-0.1, -0.1], [0.2, 0.2])})
    R = _tasks.evaluation_region(b)
    assert np.allclose(R.lo, -0.1) and np.allclose(R.hi, 0.8)
    name = "test.unsound_lower_set"

    @cmp.register(name, task="invariant_set", sources=[])
    def _(b, ctx):
        return cmp.Outcome(cmp.GuaranteeSummary("specification_satisfied"), _LowerSet(0.3))

    try:
        res = cmp.compare(
            [b], [name], cmp.Budget(n_data=100, n_test=5000, options={"n_check": 500}),
            raise_errors=True,
        )  # fmt: skip
        m = res.runs[0].metrics
        assert m["invariance_violation_rate_boundary"] > 0.5
        assert m["disturbance_margin"] <= 1.0
        assert res.runs[0].refuted
    finally:
        cmp.unregister(name)


def test_an_unbounded_safe_set_needs_an_evaluation_box():
    b = _contractive(lower_closed=True)
    b = replace(b, sets={k: v for k, v in b.sets.items() if k != "X_data"})
    assert _tasks.evaluation_region(b) is None
    assert "evaluation box" in _tasks.safe_set_problem(b)
    # an evaluation box but no bounded data domain: refused, not an error at run time
    b = replace(b, sets={**b.sets, "X_eval": core_box([-0.1, -0.1], [1, 1])})
    assert _tasks.evaluation_region(b) is not None
    assert "data domain" in _tasks.safe_set_problem(b)


class _Ball:
    """A non-box set (a disc) with a constant input: exercises the capability interface."""

    def __init__(self, c, r, u):
        self.c, self.r, self.u = np.asarray(c, float), float(r), np.asarray(u, float)

    def contains(self, x):
        x = np.atleast_2d(x)
        return np.sum(((x - self.c) / [10.0, 1.0]) ** 2, axis=1) <= self.r**2

    def safe_input(self, x):
        return self.u


def test_register_a_method_with_a_non_box_set_and_a_probabilistic_guarantee():
    name = "test.disc"
    try:

        @cmp.register(
            name,
            task="invariant_set",
            applies=lambda b: None if b.id == "acc2d_l4dc" else "only acc2d",
            sources=[cmp.Citation("makdesi2021datadriven", "test")],
        )
        def _(b, ctx):
            X, U, Xn = ctx.data(10)
            g = cmp.GuaranteeSummary("specification_satisfied", confidence=0.99)
            return cmp.Outcome(g, _Ball([20.0, 20.0], 0.5, [0.0]), {"n_samples": len(X)}, "discs")

        res = cmp.compare(["acc2d_l4dc", "lorenz_tac"], [name])
        ok, skipped = res.runs
        assert ok.status == "ok" and skipped.status == "not_applicable"
        assert skipped.message == "only acc2d"
        # the disc covers about pi/4 * (10 * 1) / (20 * 2) of the safe box
        assert abs(ok.metrics["safe_set_fraction"] - np.pi * 0.25 * 10 / 40) < 0.02
        assert ok.metrics["invariance_violation_rate"] > 0  # a constant input is not enough
        assert ok.guarantee.kind == "probabilistic"
        assert "1-beta = 0.99" in ok.guarantee.describe()
        with pytest.raises(ValueError):
            cmp.register(name, task="invariant_set")(lambda b, c: None)
    finally:
        cmp.unregister(name)


def test_errors_are_reported_or_raised():
    name = "test.broken"
    try:

        @cmp.register(name, task="model", sources=[])
        def _(b, ctx):
            raise RuntimeError("boom")

        r = cmp.run_method(name, "scalar_map_tac", cmp.Budget(n_data=10, n_test=10))
        assert r.status == "error" and "boom" in r.message
        assert cmp.get_method(name).sources == ()
        with pytest.raises(RuntimeError):
            cmp.run_method(name, "scalar_map_tac", cmp.Budget(n_data=10), raise_errors=True)
    finally:
        cmp.unregister(name)
    with pytest.raises(ValueError):
        cmp.register("test.x", task="no_such_task")
    with pytest.raises(KeyError):
        cmp.get_method("no.such.method")


def test_guarantee_summary_kinds():
    G = cmp.GuaranteeSummary
    assert G("none").kind == "none"
    assert G("model_containment").kind == "deterministic"
    assert G("value_bounds", confidence=0.9).kind == "probabilistic"
    assert G("specification_satisfied", conditional=True).kind == "conditional"
    assert G("specification_satisfied", confidence=None).kind == "conditional"
    assert G("x").status == "new_unproven"
    assert G("x", sources=(cmp.Citation("k"),)).status == "published"


def test_exports(quick, tmp_path):
    md = quick.to_markdown()
    assert "**model** on `scalar_map_tac`" in md and "ddma.growth_map" in md
    assert "not_applicable" not in md
    assert "not_applicable" in quick.to_markdown(show_skipped=True)
    cov = quick.coverage()
    assert "ddma.symbolic.monotone" in cov and "`lorenz_tac`" in cov
    p = tmp_path / "runs.json"
    quick.to_json(p, preset="quick")
    data = json.loads(p.read_text())
    assert data["preset"] == "quick" and len(data["runs"]) == len(quick.runs)
    from ddma.comparison._core import _plain

    assert json.dumps(_plain(np.array([np.inf, 1.0]))) == '["inf", 1.0]'
    assert _plain(np.float64("nan")) == "nan"
    header, rows = quick.table("model", "scalar_map_thesis")
    assert header[0] == "method" and header[-1] == "guarantee" and rows
    assert len(quick.filter(benchmark="lorenz_tac").runs) == len(cmp.methods())


def test_command_line(capsys, tmp_path):
    from ddma.comparison.__main__ import main

    assert main(["--list"]) == 0
    assert "ddma.symbolic.monotone" in capsys.readouterr().out
    md, js = tmp_path / "t.md", tmp_path / "t.json"
    rc = main(
        [
            "--benchmarks",
            "scalar_map_thesis",
            "--methods",
            "ddma.growth_map",
            "--markdown",
            str(md),
            "--json",
            str(js),
        ]
    )
    assert rc == 0 and "ddma.growth_map" in md.read_text(encoding="utf-8")
    assert json.loads(js.read_text())["runs"][0]["status"] == "ok"


def test_presets():
    assert cmp.default_budget("lorenz_tac", "full").n_data > cmp.default_budget("lorenz_tac").n_data
    assert cmp.default_budget("no_such_entry") == cmp.Budget()
    with pytest.raises(ValueError):
        cmp.default_budget("lorenz_tac", "huge")


@pytest.mark.slow
def test_full_comparison():
    """The full preset (minutes): opt in with ``pytest -m slow``."""
    res = cmp.compare(preset="full")
    assert not [r for r in res.runs if r.status == "error"]
    for r in res.ok("model"):
        assert r.metrics["soundness_rate"] == 1.0
        if r.guarantee.kind == "deterministic":
            assert r.metrics.get("soundness_rate_vertices", 1.0) == 1.0
    for r in res.ok("invariant_set"):
        assert r.metrics.get("invariance_violation_rate", 0.0) == 0.0
        if r.guarantee.kind == "deterministic":
            assert r.metrics.get("invariance_violation_rate_vertices", 0.0) == 0.0


class _Everything:
    """A fake result that claims the whole space and always applies one input."""

    def __init__(self, u):
        self.u = np.asarray(u, float)

    def contains(self, x):
        return np.ones(np.atleast_2d(x).shape[0], bool)

    def safe_input(self, x):
        return self.u


def test_a_set_larger_than_the_safe_set_is_caught():
    # contains() is True everywhere, so successors are always "in the set"; the one-step
    # check must still count successors that leave the safe set
    name = "test.everything"
    try:

        @cmp.register(name, task="invariant_set", sources=[])
        def _(b, ctx):
            g = cmp.GuaranteeSummary("specification_satisfied")
            return cmp.Outcome(g, _Everything(b.sets["U"].lo), {}, "everything")

        (run,) = cmp.compare(["acc2d_l4dc"], [name]).runs
        assert run.status == "ok"
        assert run.metrics["safe_set_fraction"] == 1.0
        assert run.metrics["invariance_violation_rate"] > 0
    finally:
        cmp.unregister(name)


def test_disturbance_vertices():
    from ddma.comparison._tasks import disturbance_vertices

    assert disturbance_vertices(None) is None
    W = benchmarks.get("lorenz_tac").noise.process
    V = disturbance_vertices(W)
    assert V.shape == (8, 3)
    assert len({tuple(v) for v in V}) == 8
    assert np.all((V == W.lo) | (V == W.hi))
    # many vertices: the two extreme corners plus distinct random ones
    from ddma.core import Box

    big = Box(np.zeros(10), np.ones(10))
    V = disturbance_vertices(big, np.random.default_rng(1), max_vertices=16)
    assert V.shape == (16, 10) and len({tuple(v) for v in V}) == 16
    assert any(np.all(v == 0) for v in V) and any(np.all(v == 1) for v in V)
    with pytest.raises(ValueError):
        disturbance_vertices(big, max_vertices=1)


class _Gap:
    """A two-box set on the first axis with a gap; the vertices of W jump over the gap."""

    def __init__(self, S, u, gap):
        self.S, self.u, self.gap = S, np.asarray(u, float), gap

    def contains(self, x):
        x = np.atleast_2d(x)
        g0, g1 = self.gap
        return np.asarray(self.S.contains(x), bool) & ~((x[:, 0] > g0) & (x[:, 0] < g1))

    def safe_input(self, x):
        return self.u


def test_vertex_rate_is_never_below_the_random_rate_for_a_non_convex_set():
    name = "test.gap"
    try:

        @cmp.register(name, task="invariant_set", sources=[])
        def _(b, ctx):
            from ddma.comparison._tasks import safe_box

            S, U = safe_box(b), b.sets["U"]
            c = (S.lo[0] + S.hi[0]) / 2
            g = cmp.GuaranteeSummary("specification_satisfied")
            return cmp.Outcome(g, _Gap(S, (U.lo + U.hi) / 2, (c - 1e-3, c + 1e-3)), {}, "gap")

        (run,) = cmp.compare(["lorenz_tac"], [name]).runs
        m = run.metrics
        assert m["invariance_violation_rate_vertices"] >= m["invariance_violation_rate"]
    finally:
        cmp.unregister(name)


class _ShrunkW:
    """An unsound model of F(z) = f(z) + w: the exact value set for W shrunk by half."""

    def __init__(self, benchmark):
        self.s, W = benchmark.system, benchmark.system.disturbance.support
        self.c, self.r = (W.lo + W.hi) / 2, (W.hi - W.lo) / 4

    def bounds(self, z):
        z = np.atleast_2d(z)
        y = self.s.evaluate(z, np.tile(self.c, (len(z), 1)))
        return y - self.r, y + self.r


def test_vertex_soundness_catches_a_model_built_with_a_smaller_W():
    name = "test.shrunk_w"
    try:

        @cmp.register(name, task="model", sources=[], access="model")
        def _(b, ctx):
            g = cmp.GuaranteeSummary("model_containment")
            return cmp.Outcome(g, _ShrunkW(b), {}, "box")

        (run,) = cmp.compare(["scalar_map_tac"], [name]).runs
        m = run.metrics
        assert run.status == "ok"
        # random w is often inside the shrunk box, every vertex of W is outside it
        assert m["soundness_rate"] > 0.1
        assert m["soundness_rate_vertices"] == 0.0
    finally:
        cmp.unregister(name)


class _SafeBox:
    """The whole safe set with one fixed input (not invariant at the edges)."""

    def __init__(self, S, u):
        self.S, self.u = S, np.asarray(u, float)

    def contains(self, x):
        return np.asarray(self.S.contains(np.atleast_2d(x)), bool)

    def safe_input(self, x):
        return self.u


def test_vertex_invariance_is_at_least_as_strict_for_a_box_set():
    # for a box set and an additive box W, a random w that leads outside implies a vertex
    # of W that leads outside, so the vertex rate is never below the random one
    name = "test.safe_box"
    try:

        @cmp.register(name, task="invariant_set", sources=[])
        def _(b, ctx):
            from ddma.comparison._tasks import safe_box

            U = b.sets["U"]
            g = cmp.GuaranteeSummary("specification_satisfied")
            return cmp.Outcome(g, _SafeBox(safe_box(b), (U.lo + U.hi) / 2), {}, "box")

        (run,) = cmp.compare(["lorenz_tac"], [name]).runs
        m = run.metrics
        assert m["invariance_violation_rate_vertices"] >= m["invariance_violation_rate"]
        assert m["invariance_violation_rate_vertices"] > 0
        # no disturbance: no vertex metric
        (run,) = cmp.compare(["acc2d_l4dc"], [name]).runs
        assert "invariance_violation_rate_vertices" not in run.metrics
    finally:
        cmp.unregister(name)


@pytest.mark.parametrize(
    "bid",
    [
        "lotka_volterra_2d",
        "lotka_volterra_2d_euler",
        "jet_engine_lavaei",
        "nonlinear_chain_10d",
        "nonlinear_chain_10d_open",
        "nonlinear_ring_samari",
    ],
)
def test_knowledge_jacobian_bounds_hold_on_the_entry(bid):
    """The registered Jacobian bounds contain central-difference Jacobians of the entry's
    dynamics at random points of X x U (and the open chain has no wrap-around entries)."""
    b = benchmarks.get(bid)
    k = cmp.knowledge(b)
    s = b.system
    n, m = s.n_x, s.n_u
    rng = np.random.default_rng(3)
    X, U = b.sets["X"].sample(rng, 300), b.sets["U"].sample(rng, 300)
    h = 1e-6
    for j in range(n + m):
        e = np.zeros(n + m)
        e[j] = h
        col = (s.step(X + e[:n], U + e[n:]) - s.step(X - e[:n], U - e[n:])) / (2 * h)
        assert np.all(col >= k.J_lo[:, j] - 1e-6) and np.all(col <= k.J_hi[:, j] + 1e-6)
    if bid == "nonlinear_chain_10d_open":
        assert k.J_lo[0, n - 1] == k.J_hi[0, n - 1] == 0 == k.J_lo[n - 1, 0] == k.J_hi[n - 1, 0]


# ----------------------------------------------------------------------------- M1 review (H1)


def test_boundary_points_lie_on_the_boundary():
    from ddma.comparison._tasks import boundary_points

    def disc(x):
        return np.sum(np.atleast_2d(x) ** 2, axis=1) <= 1.0

    rng = np.random.default_rng(0)
    pts = rng.uniform(-2, 2, (4000, 2))
    inside = disc(pts)
    e = boundary_points(disc, pts[inside], pts[~inside], rng, 500)
    assert e.shape == (500, 2) and np.all(disc(e))
    r = np.linalg.norm(e, axis=1)
    assert np.all(r <= 1.0) and np.all(r > 1.0 - 6e-6)  # 20 halvings of <= 4 sqrt(2)
    assert boundary_points(disc, pts[inside], pts[:0], rng, 10).shape == (0, 2)


def _register_shrunk_w_symbolic(name, scale):
    """ddma.symbolic.bounded_derivatives with W scaled by ``scale`` (unsound below 1)."""
    from ddma import BoundedDerivativeModel
    from ddma.catalogue import _helpers as _builtin

    @cmp.register(name, task="invariant_set", sources=[], replace_existing=True)
    def _(b, ctx):
        k = cmp.knowledge(b)
        n = b.n_x

        def model(X, U, Xn, joint):
            return BoundedDerivativeModel.from_data(
                X, U, Xn, joint, k.J_lo[:, :n], k.J_hi[:, :n], k.J_lo[:, n:], k.J_hi[:, n:],
                scale * k.w_lo, scale * k.w_hi, features=k.features, method="growth",
            )  # fmt: skip

        res, m, _, _ = _builtin._symbolic(b, ctx, model)
        return cmp.Outcome(cmp.GuaranteeSummary("specification_satisfied"), res, m, "cells")


def test_a_set_that_ignores_the_disturbance_is_refuted():
    # M1 review, H1: on lorenz_tac a symbolic set built with W = 0 is larger than the sound
    # one and passes the uniform checks (random and vertex w), since it fails only within
    # about |W| of its boundary; the boundary check and the margin search find it
    names = {"test.w1": 1.0, "test.w0": 0.0}
    try:
        for name, scale in names.items():
            _register_shrunk_w_symbolic(name, scale)
        res = cmp.compare(["lorenz_tac"], list(names))
        sound, unsound = (res.filter(method=n).runs[0] for n in names)
        assert sound.status == unsound.status == "ok"
        assert unsound.metrics["safe_set_fraction"] > sound.metrics["safe_set_fraction"]
        assert unsound.metrics["invariance_violation_rate_vertices"] == 0.0  # blind spot
        assert unsound.metrics["disturbance_margin"] <= 1.0
        assert unsound.refuted and "disturbance_margin" in unsound.refuted
        assert "refuted" in unsound.guarantee_label()
        assert sound.metrics["disturbance_margin"] > 1.0 and sound.refuted is None
        assert res.as_dicts()[1]["refuted"] == unsound.refuted
    finally:
        for name in names:
            cmp.unregister(name)


# ---------------------------------------------------- M1 review (H2, H7, H11, H12, H15)


class _Unbounded:
    def bounds(self, z):
        z = np.atleast_2d(z)
        return np.full((len(z), 1), -np.inf), np.full((len(z), 1), np.inf)


class _Empty:
    def contains(self, x):
        return np.zeros(np.atleast_2d(x).shape[0], bool)

    def safe_input(self, x):
        return None


def test_vacuous_and_refuted_results_are_labelled():
    names = ("test.unbounded", "test.empty", "test.shrunk_w_label")
    try:

        @cmp.register(names[0], task="model", sources=[])
        def _(b, ctx):
            return cmp.Outcome(cmp.GuaranteeSummary("model_containment"), _Unbounded())

        @cmp.register(names[1], task="invariant_set", sources=[])
        def _(b, ctx):
            return cmp.Outcome(cmp.GuaranteeSummary("specification_satisfied"), _Empty())

        @cmp.register(names[2], task="model", sources=[], access="model")
        def _(b, ctx):
            return cmp.Outcome(cmp.GuaranteeSummary("model_containment"), _ShrunkW(b))

        res = cmp.compare(["scalar_map_tac", "acc2d_l4dc"], list(names))
        unb = res.filter(method=names[0], benchmark="scalar_map_tac").runs[0]
        assert unb.metrics["soundness_rate"] == 1.0  # sound, but says nothing
        assert unb.vacuous == "bounded at no test point" and unb.refuted is None
        emp = res.filter(method=names[1], benchmark="acc2d_l4dc").runs[0]
        assert emp.vacuous == "no test point in the set"
        assert "vacuous: no test point in the set" in emp.guarantee_label()
        shr = res.filter(method=names[2], benchmark="scalar_map_tac").runs[0]
        assert shr.refuted and "soundness_rate_vertices" in shr.refuted
        md = res.to_markdown()
        assert "vacuous: bounded at no test point" in md and "refuted:" in md
        # a probabilistic guarantee is not "refuted" by a nonzero rate
        g = cmp.GuaranteeSummary("model_containment", confidence=0.9)
        assert replace(shr, guarantee=g).refuted is None
    finally:
        for n in names:
            cmp.unregister(n)


def test_task_applicability_comes_before_the_method():
    # M1 review, H7: a method with the default "applies" is skipped (not an error) where
    # its task cannot be evaluated: continuous time, finite sets, maps vs systems
    names = ("test.any_set", "test.any_model")
    try:

        @cmp.register(names[0], task="invariant_set", sources=[])
        def _(b, ctx):
            return cmp.Outcome(cmp.GuaranteeSummary("specification_satisfied"), _Empty())

        @cmp.register(names[1], task="model", sources=[])
        def _(b, ctx):
            return cmp.Outcome(cmp.GuaranteeSummary("model_containment"), _Unbounded())

        res = cmp.compare(methods=list(names))
        assert not [r for r in res.runs if r.status == "error"], [
            (r.method, r.benchmark, r.message) for r in res.runs if r.status == "error"
        ]
        by = {(r.method, r.benchmark): r for r in res.runs}
        # the vehicle entry is lower closed and sampled: the task applies
        assert by[(names[0], "vehicle_ct_saoud")].status == "ok"
        for bid in ("unicycle_mpc_safe",):
            r = by[(names[0], bid)]
            assert r.status == "not_applicable" and r.message.startswith("task 'invariant_set'")
        # a continuous-time entry with a sampling period is run through its sampled system
        r = by[(names[0], "dcdc_boost")]
        assert r.status == "ok" and "sampled with period 0.5" in r.message
        assert by[(names[1], "acc2d_l4dc")].status == "not_applicable"
        assert by[(names[1], "scalar_map_tac")].status == "ok"
    finally:
        for n in names:
            cmp.unregister(n)


def test_missing_capabilities_and_raising_applies():
    names = ("test.no_bounds", "test.none", "test.bad_applies")
    try:

        @cmp.register(names[0], task="model", sources=[])
        def _(b, ctx):
            return cmp.Outcome(cmp.GuaranteeSummary("model_containment"), object())

        @cmp.register(names[1], task="invariant_set", sources=[])
        def _(b, ctx):
            return cmp.Outcome(cmp.GuaranteeSummary("specification_satisfied"), None)

        @cmp.register(names[2], task="model", sources=[], applies=lambda b: 1 / 0)
        def _(b, ctx):
            raise AssertionError("not reached")

        res = cmp.compare(["scalar_map_tac", "acc2d_l4dc"], list(names))
        r0 = res.filter(method=names[0], benchmark="scalar_map_tac").runs[0]
        assert r0.status == "ok" and "BoxBounds" in r0.message
        assert r0.vacuous == "the result lacks BoxBounds"
        assert "soundness_rate" not in r0.metrics
        r1 = res.filter(method=names[1], benchmark="acc2d_l4dc").runs[0]
        assert r1.status == "ok" and "Membership" in r1.message and "StaticController" in r1.message
        r2 = res.filter(method=names[2], benchmark="scalar_map_tac").runs[0]
        assert r2.status == "error" and "ZeroDivisionError" in r2.message
    finally:
        for n in names:
            cmp.unregister(n)


def test_budget_is_hashable():
    a = cmp.Budget(options={"margin": 0.01, "cells": [1, 2]})
    b = cmp.Budget(options={"cells": [1, 2], "margin": 0.01})
    assert a == b and hash(a) == hash(b)
    assert len({a, b, cmp.Budget()}) == 2
    c = cmp.Budget(options={"m": {"a": 1, "b": 2}, 1: 0})
    assert hash(c) == hash(cmp.Budget(options={1: 0, "m": {"b": 2, "a": 1}}))


def test_command_line_shows_skipped_runs(tmp_path):
    from ddma.comparison.__main__ import main

    md = tmp_path / "t.md"
    args = ["--benchmarks", "acc2d_l4dc", "--methods", "ddma.growth_map", "--markdown", str(md)]
    assert main(args) == 0 and "not_applicable" not in md.read_text(encoding="utf-8")
    assert main([*args, "--show-skipped"]) == 0 and "not_applicable" in md.read_text(
        encoding="utf-8"
    )


# --------------------------------------------------------------------- M1 review (H4, H5, H9)


def test_builtin_summaries_agree_with_the_core_guarantees(quick):
    # M1 review, H4: the table's summary is built from the core guarantee of the object
    # the run returns; the symbolic controllers keep the shared claim key (M0 call 2)
    done = set()
    for r in quick.ok():
        if r.method in done or not r.method.startswith("ddma."):
            continue
        done.add(r.method)
        ctx = cmp.Context(benchmarks.get(r.benchmark), r.budget)
        b = ctx.benchmark  # the sampled entry for a continuous-time one
        m = cmp.get_method(r.method)
        out = m.run(cmp.MethodView(b, m.access), cmp.MethodContext(ctx))
        res = out.result
        # the core object: a controller (CellSet), a wrapped model, or the result itself
        from ddma.catalogue import _helpers as bi
        from ddma.methods.bounded_derivatives_recipe import _MapBounds
        from ddma.methods.growth_recipe import _Scalar

        unwrap = {bi.CellSet: "controller", _MapBounds: "model", _Scalar: "m"}
        obj = getattr(res, unwrap[type(res)]) if type(res) in unwrap else res
        core = obj.guarantee
        expected = cmp.GuaranteeSummary.from_guarantee(core)
        assert out.guarantee == expected, r.method
    # every built-in with an ok run in the quick preset
    assert done == {name for name, n in OK_RUNS.items() if n > 0}


def test_estimated_bounds_make_the_returned_object_conditional(quick):
    est = [r for r in quick.ok() if r.method == "ddma.symbolic.bounded_derivatives.estimated"]
    if not est:
        pytest.skip("needs SciPy")
    for r in est:
        g = r.guarantee
        assert g.kind == "conditional" and g.confidence is None
        assert "growth_inequality" in g.assumptions
        assert "R-0008" in g.results and "R-0015" not in g.results
    # the reach variants attach the records before the controller takes the guarantee
    reach = [
        r
        for r in quick.ok()
        if r.method.startswith("ddma.symbolic.bounded_derivatives.estimated.")
        and r.method.endswith(".reach")
    ]
    assert reach
    for r in reach:
        assert r.guarantee.kind == "conditional" and r.guarantee.confidence is None, r.method
        assert "growth_inequality" in r.guarantee.assumptions, r.method
        if ".cells." in r.method:  # no fresh-pair statement is carried to the cell model
            assert "R-0008" not in r.guarantee.results, r.method
    emb = [r for r in quick.ok() if r.method == "ddma.embedding_envelope"]
    assert all(r.guarantee.relation is None for r in emb)  # no abstraction is built


def test_from_guarantee_reads_the_whole_chain():
    from ddma.core import Assumption, Citation, ControlledInvariance, Guarantee, ModelContainment

    a = Assumption(
        "x", "test", certified=False, source=Citation("k1", "Prop. 1"), results=("R-0008",)
    )
    inner = Guarantee(ModelContainment(), assumptions=(a,), sources=(Citation("k2", "Thm. 1"),),
                      results=("R-0001",))  # fmt: skip
    outer = Guarantee(ControlledInvariance(), sources=(Citation("k3", "Thm. 2"),),
                      depends_on=(inner,), status="new_unproven", results=("R-0002",))  # fmt: skip
    g = cmp.GuaranteeSummary.from_guarantee(outer)
    assert g.results == ("R-0002", "R-0001", "R-0008")
    assert [c.key for c in g.sources] == ["k3", "k2", "k1"]
    assert g.assumptions == ("x",) and g.kind == "conditional" and g.unproven


def test_seeds_give_one_row_per_method_with_a_spread():
    res = cmp.compare(["scalar_map_tac"], ["ddma.partitioned_simulating_map"], seeds=[0, 1, 2])
    assert [r.budget.seed for r in res.runs] == [0, 1, 2]
    header, rows = res.table("model", "scalar_map_tac")
    assert len(rows) == 1
    mu = rows[0][header.index("mu")]
    vals = [r.metrics["mu"] for r in res.runs]
    assert isinstance(mu, cmp.Spread) and mu.n == 3
    assert mu.min == min(vals) and mu.max == max(vals) and mu.median == float(np.median(vals))
    assert rows[0][header.index("n_samples")].median == 10_000  # counts stay integers
    assert "[" in res.to_markdown()


def test_linear_entries_get_exact_knowledge_and_acc_force_is_excluded():
    b = benchmarks.get("thermal_two_zone")
    k = cmp.knowledge(b)
    s = b.system
    np.testing.assert_array_equal(k.J_lo, np.hstack([s.A, s.B]))
    np.testing.assert_array_equal(k.J_hi, k.J_lo)
    W, E = b.noise.process, np.asarray(s.E)
    for w in W.sample(np.random.default_rng(0), 200):  # E w lies in the box
        assert np.all(k.w_lo <= E @ w + 1e-12) and np.all(E @ w <= k.w_hi + 1e-12)
    np.testing.assert_allclose(k.w_hi, np.abs(E) @ W.hi)  # tight (W is symmetric here)
    assert cmp.knowledge(benchmarks.get("acc_force_ifac")).excluded
    r = cmp.run_method("ddma.symbolic.monotone", "acc_force_ifac")
    assert r.status == "not_applicable"  # the task refuses it first: safe set not in X


def test_several_seeds_keep_failures_and_odd_values_visible():
    name = "test.flaky"
    try:
        calls = []  # methods do not see the seed; the seeds run in order 0, 1, 2

        @cmp.register(name, task="model", sources=[])
        def _(b, ctx):
            seed = len(calls)
            calls.append(seed)
            if seed == 1:
                raise RuntimeError("seed 1 fails")
            m = {"n_samples": 5, "flag": seed == 0, "x": np.nan if seed else 2.0}
            return cmp.Outcome(None, _Unbounded(), m)

        res = cmp.compare(["scalar_map_tac"], [name], seeds=[0, 1, 2])
        assert "ok 2/3, error 1/3" in res.coverage()
        header, (row,) = res.table("model", "scalar_map_tac")
        assert "ok in 2/3 runs" in row[-1]
        assert row[header.index("flag")] == "varies"
        x = row[header.index("x")]
        assert x.n == 1 and x.median == 2.0 and "(n = 1)" in str(x)
        res.to_markdown()  # no error with a run without a guarantee
        with pytest.raises(ValueError):
            cmp.compare(["scalar_map_tac"], [name], seeds=[])
    finally:
        cmp.unregister(name)


def test_estimated_bounds_keep_the_sparsity_prior(quick):
    est = [
        r
        for r in quick.ok()
        if r.method == "ddma.symbolic.bounded_derivatives.estimated" and r.benchmark == "lorenz_tac"
    ]
    if not est:
        pytest.skip("needs SciPy")
    assert set(est[0].guarantee.assumptions) == {"growth_inequality", "sparsity"}


def test_linear_entry_with_a_distribution_only_gets_no_knowledge():
    from dataclasses import replace as dc_replace

    from ddma.core import Uncertainty

    b = benchmarks.get("thermal_two_zone")
    s = dc_replace(b.system, disturbance=Uncertainty(distribution="gaussian"))
    k = cmp.knowledge(dc_replace(b, id="thermal_gauss", system=s))
    assert k.J_lo is None and k.w_lo is None


def test_a_safe_set_outside_X_is_refused():
    # maintainer's decision (2026-12-07): the safe set lies inside X, successors are tested
    # against the safe set as specified
    from dataclasses import replace as dc_replace

    from ddma.benchmarks import Box, Specification

    b = _contractive()
    wide = dc_replace(b, spec=Specification("safety", {"safe": Box([-1, -1], [0.8, 0.8])}))
    r = cmp.run_method("ddma.embedding_envelope", wide)
    assert r.status == "not_applicable" and "not inside X" in r.message
    for bid in ("acc_force_ifac",):  # safe set unbounded below, X bounded
        assert "not inside X" in cmp.run_method("ddma.symbolic.monotone", bid).message


def test_methods_see_a_view_without_the_true_system_or_the_test_seed():
    seen = {}
    b = replace(_contractive(), sets={**_contractive().sets, "X_eval": core_box([0, 0], [1, 1])})
    try:

        @cmp.register("test.data_track", task="invariant_set", sources=[])
        def _(view, ctx):
            seen["data"] = (view, ctx)
            with pytest.raises(AttributeError, match="access='model'"):
                view.system  # noqa: B018
            with pytest.raises(ValueError, match="reserved"):
                ctx.rng("invariance-test")
            with pytest.raises(AttributeError):
                view.spec = None
            return cmp.Outcome(cmp.GuaranteeSummary("specification_satisfied"), _LowerSet(-1.0))

        @cmp.register("test.model_track", task="invariant_set", sources=[], access="model")
        def _(view, ctx):
            seen["model"] = view.system
            return cmp.Outcome(cmp.GuaranteeSummary("specification_satisfied"), _LowerSet(-1.0))

        res = cmp.compare(
            [b], ["test.data_track", "test.model_track"], cmp.Budget(n_data=50, n_test=200),
            raise_errors=True,
        )  # fmt: skip
        view, ctx = seen["data"]
        assert isinstance(view, cmp.MethodView) and isinstance(ctx, cmp.MethodContext)
        assert ctx.budget.seed is None and view.n_x == 2 and view.n_u == 1
        assert is_discrete_time(view)
        assert not hasattr(ctx, "benchmark") and "X_eval" not in view.sets
        assert seen["model"] is b.system
        by = {r.method: r for r in res.runs}
        assert by["test.data_track"].access == "data"
        assert by["test.model_track"].as_dict()["access"] == "model"
        _, rows = res.table("invariant_set", b.id)
        assert {r[0] for r in rows} == {"test.data_track", "test.model_track (model)"}
    finally:
        cmp.unregister("test.data_track")
        cmp.unregister("test.model_track")
    with pytest.raises(ValueError, match="access"):
        cmp.register("test.bad", task="invariant_set", access="oracle")(lambda v, c: None)


@pytest.mark.parametrize("entry", sorted(_tasks.TRIVIALLY_INVARIANT))
def test_trivially_invariant_entries(entry):
    # the safe set is invariant under the constant input u = 0 (M1 review, H8): random
    # points and every vertex stay in it
    b = benchmarks.get(entry)
    S = b.spec.sets["safe"]
    rng = np.random.default_rng(0)
    n = b.system.n_x
    corners = np.array(np.meshgrid(*[[0, 1]] * n)).reshape(n, -1).T
    pts = np.vstack([S.sample(rng, 20_000), S.lo + corners * (S.hi - S.lo)])
    nxt = b.system.step(pts, np.zeros((len(pts), b.system.n_u)))
    assert np.all(S.contains(nxt))
    run = cmp.run_method("ddma.embedding_envelope", b, cmp.Budget(n_data=200, n_test=500))
    assert run.status == "ok" and "invariant under the constant input" in run.message


def test_workers_give_the_same_runs():
    # compare(workers=...) runs each entry in its own process: same runs, same order
    ids = ["scalar_map_thesis", "acc2d_l4dc"]
    names = ["ddma.growth_map", "ddma.minimal_simulating_map"]
    seen = []
    one = cmp.compare(ids, names)
    two = cmp.compare(ids, names, workers=2, progress=seen.append)
    assert len(one.runs) == len(two.runs) == len(seen) == 4

    def timeless(r):
        return {k: v for k, v in r.metrics.items() if not k.endswith("time_s")}

    def close(x, y):
        # BLAS may use fewer threads in a worker, so sums can round differently
        if isinstance(x, float) and isinstance(y, float):
            return x == pytest.approx(y, rel=1e-6, nan_ok=True)
        return repr(x) == repr(y)

    for a, b, c in zip(one.runs, two.runs, seen):
        assert (a.method, a.benchmark, a.status, a.message) == (
            b.method,
            b.benchmark,
            b.status,
            b.message,
        )
        ta, tb = timeless(a), timeless(b)
        assert ta.keys() == tb.keys() and all(close(ta[k], tb[k]) for k in ta)
        assert a.guarantee == b.guarantee
        assert c is b
    with pytest.raises(ValueError, match="by ID"):
        cmp.compare([benchmarks.get("scalar_map_thesis")], names, workers=2)
    with pytest.raises(ValueError, match="workers must be"):
        cmp.compare(ids, names, workers=-1)
