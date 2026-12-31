"""Batch H3 of the comparison: the continuous-time entries of Girard-Pola-Tabuada 2010 and
Pola-Tabuada 2009, the DC motor entry of Pola-Tabuada 2009, the multi-layered safety entry
of Hsu et al. 2018, and the sample-and-hold check of the invariant-set task."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

import ddma.comparison as cmp
from ddma.benchmarks import dc_motor, get
from ddma.comparison import Budget
from ddma.core import Box
from ddma.numerics.certificates import sdp_available

pytest.importorskip("scipy")


def _ok(run):
    assert run.status == "ok", run.message
    return run.metrics


def test_affine_modes_read_continuous_time_vector_fields():
    from ddma.benchmarks.dcdc_boost import A1, A2, B
    from ddma.core import SwitchedSystem
    from ddma.methods.switched_symbolic import affine_modes

    b = get("dcdc_boost")
    modes = affine_modes(SwitchedSystem.from_inputs(b.system, b.sets["U"]), b.sets["X"])
    for (A, off), A_true in zip(modes, (A1, A2)):
        assert np.allclose(A, A_true, atol=1e-12)
        assert np.allclose(off, B, atol=1e-12)


@pytest.mark.skipif(not sdp_available(), reason="needs CVXPY with an SDP solver")
def test_girard_continuous_entry_is_published_and_sound():
    run = cmp.run_method("ddma.switched_symbolic.safety.continuous", get("dcdc_boost"))
    m = _ok(run)
    assert run.guarantee.status == "published"
    assert m["safe_set_fraction"] > 0.3
    assert m["invariance_violation_rate"] == 0
    assert m["invariance_violation_rate_boundary"] == 0
    # the discrete-time analogue on the same entry stays new_unproven
    disc = cmp.run_method("ddma.switched_symbolic.safety", get("dcdc_boost"))
    assert disc.guarantee.status == "new_unproven"


def test_dc_motor_entry_and_its_exact_sampler():
    from scipy.linalg import expm

    b = get("dc_motor_pola")
    s = dc_motor.sample_exact(b.system, dc_motor.TAU)
    assert np.allclose(s.A, expm(dc_motor.A * dc_motor.TAU))
    # zero-order hold of B and E against a fine quadrature of int_0^tau e^(A s) ds
    ts = np.linspace(0, dc_motor.TAU, 20001)
    integral = np.trapezoid([expm(dc_motor.A * t) for t in ts], ts, axis=0)
    assert np.allclose(s.B, integral @ dc_motor.B, atol=1e-6)
    assert np.allclose(s.E, integral @ dc_motor.E, atol=1e-6)
    assert s.time.sampled_from.scheme == "exact"
    # the source's (5.5) needs ||e^(5A)||_inf < 1 (0.1317, reproductions/sicon2009_pola.py)
    assert abs(np.abs(s.A).sum(axis=1).max() - 0.1317) < 1e-4


def test_pola_continuous_entry_on_the_dc_motor():
    run = cmp.run_method("ddma.linear_symbolic.safety.continuous", get("dc_motor_pola"))
    m = _ok(run)
    assert m["safe_set_fraction"] > 0.9
    assert m["invariance_violation_rate_vertices"] == 0
    assert m["invariance_violation_rate_boundary_vertices"] == 0
    # relation published (continuous time, s = 1); the safety controller rests on ddma's
    # elementary refinement step (R-0043), so the run is new_unproven
    assert run.guarantee.status == "new_unproven"
    assert "relation published" in run.message
    # the sampled (discrete-time) entry is a LinearSystem, so the discrete version runs too
    assert cmp.run_method("ddma.linear_symbolic.safety", get("dc_motor_pola")).status == "ok"


def test_pola_continuous_entry_refuses_entries_it_does_not_cover():
    run = cmp.run_method("ddma.linear_symbolic.safety.continuous", get("dcdc_boost"))
    assert run.status == "not_applicable"
    run = cmp.run_method("ddma.linear_symbolic.safety.continuous", get("thermal_two_zone"))
    assert run.status == "not_applicable"


@pytest.mark.parametrize(
    ("bid", "cells", "least"), [("dcdc_boost", 200, 0.3), ("dc_motor_pola", 20, 0.9)]
)
def test_hsu_safety_entry(bid, cells, least):
    run = cmp.run_method("ddma.multilayer.lazy_safety", get(bid), Budget(cells=cells))
    m = _ok(run)
    assert run.guarantee.status == "published"
    assert m["safe_set_fraction"] > least
    assert m["invariance_violation_rate"] == 0
    assert "verified on the abstraction: True" in run.message
    assert "disturbance_margin" not in m  # not computed for sample-and-hold results


def test_hsu_safety_with_one_layer_matches_the_single_layer_fixed_point():
    """With one layer the multi-layered safety domain is the shared safety fixed point of
    layer 0 (hsu2018lazy, Thms. 1, 3; tests/test_multilayer.py checks the library)."""
    b = get("dcdc_boost")
    one = cmp.run_method(
        "ddma.multilayer.lazy_safety", b, Budget(cells=200, options={"n_layers": 1})
    )
    three = cmp.run_method("ddma.multilayer.lazy_safety", b, Budget(cells=200))
    assert _ok(three)["representation_size"] > 0
    # the three-layer domain (in finest cells) is at least the single-layer one
    assert _ok(three)["safe_set_fraction"] >= _ok(one)["safe_set_fraction"] - 0.01


class _Hold:
    """A sample-and-hold result on x+ = x + u: the set is [0, 1]; input +0.4 below 0.5,
    -0.4 above, held for ``n`` base steps."""

    def __init__(self, n):
        self.n = n

    def contains(self, x):
        x = np.atleast_2d(x)
        return (x[:, 0] >= 0) & (x[:, 0] <= 1)

    def hold_input(self, x):
        return (np.array([0.4]) if x[0] < 0.5 else np.array([-0.4])), self.n

    def safe_input(self, x):
        return self.hold_input(x)[0]


def test_held_steps_check_every_base_step():
    from ddma.benchmarks import Benchmark, Source, Specification
    from ddma.comparison._tasks import _one_step
    from ddma.core import DiscreteTimeSystem

    X = Box([-1.0], [2.0])
    U = Box([-1.0], [1.0])
    sysm = DiscreteTimeSystem(lambda x, u, w: x + u, X, U)
    b = Benchmark(
        id="hold_toy", catalogue_id="T", title="toy", system=sysm, sets={"X": X, "U": U},
        spec=Specification("safety", {"safe": Box([0.0], [1.0])}),
        source=Source("hsu2018lazy", "toy"), tags=set(),
    )  # fmt: skip
    S = Box([0.0], [1.0])
    rng = np.random.default_rng(0)
    xs = np.array([[0.1], [0.3]])
    # one step: 0.1 -> 0.5, 0.3 -> 0.7, all safe
    assert _one_step(b, _Hold(1), S, xs, rng, None) == (0, 0)
    # input held for two steps: 0.1 -> 0.5 -> 0.9 is safe; 0.3 -> 0.7 -> 1.1 leaves S at the
    # second base step
    assert _one_step(b, _Hold(2), S, xs, rng, None)[0] == 1


def test_polytope_image_under_a_nearly_singular_map():
    """The sampled motor's e^(5A) has condition number 5e7: the image's rows are scaled so
    that the linear programs succeed, and the image is the hull of the vertex images."""
    from ddma.core.geometry.polytope import Polytope

    s = dc_motor.sample_exact(get("dc_motor_pola").system, dc_motor.TAU)
    P = Polytope.from_box(Box([0.0, 0.0], [0.03, 0.03])).affine_image(s.A)
    V = np.array(list(itertools.product([0, 0.03], [0, 0.03]))) @ s.A.T
    hull = P.box_hull()
    assert np.allclose(hull.lo, V.min(0), atol=1e-12)
    assert np.allclose(hull.hi, V.max(0), atol=1e-12)


def test_continuous_entries_refuse_a_variant_with_other_dynamics():
    """The continuous-time methods read the registry's system by the entry's id: a variant
    with the same id but other dynamics is refused, not certified with the wrong model, and
    loses the growth bound of the source's motor."""
    import dataclasses

    from ddma.catalogue._knowledge import knowledge
    from ddma.comparison._core import sampled_entry

    b = get("dc_motor_pola")
    other = dataclasses.replace(b, system=dataclasses.replace(b.system, A=b.system.A * 1.5))
    run = cmp.run_method("ddma.linear_symbolic.safety.continuous", other)
    assert run.status == "not_applicable"
    assert knowledge(sampled_entry(other)).growth_bound is None
    assert knowledge(sampled_entry(b)).growth_bound is not None
