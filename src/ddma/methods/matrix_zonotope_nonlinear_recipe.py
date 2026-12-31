"""Catalogue recipes of data-driven reachability of polynomial systems with matrix zonotopes
(Alanwar et al. 2023, Sec. V-A, Alg. 5, :mod:`ddma.methods.matrix_zonotope_nonlinear`).

- ``ddma.matrix_zonotope.polynomial.safety`` (``invariant_set``): the one-step map of Alg. 5
  as a successor oracle (:class:`~ddma.methods.matrix_zonotope_nonlinear.PolynomialOracle`;
  Thm. 4 with N = 1 from each cell), the grid abstraction of
  :func:`ddma.core.bound.oracles.build_oracle_abstraction` and the maximal safety controller, on
  the grid and input points of the other box-image methods;
- ``ddma.matrix_zonotope.polynomial.mean_value.safety``: the same with every box cut by its
  mean value form (R-0092 item 6; standard in interval analysis, not in the source).

Both use the entry's transitions, its noise bound and a bound on the degree of the polynomial
(``Knowledge.polynomial_degree``), and no Jacobian bounds. The bounded-derivative methods
(``ddma.symbolic.bounded_derivatives``) use Jacobian bounds and no polynomial structure on the
same entries.
"""

from __future__ import annotations

import numpy as np

from ..catalogue import Complexity, ComplexityStep, Outcome
from ..catalogue._helpers import CellSet, _needs, _summary, ctx_cells, input_points
from ..catalogue._knowledge import knowledge
from ..catalogue._records import grid_record
from ..comparison._core import register
from ..core import ANY_TRUE_TRANSITIONS, Citation
from ..core.guarantee.builders import Scope
from .matrix_zonotope_reachability import SOURCE

#: default number of transitions used (options["mz_data"]): Alg. 5's set of coefficients does
#: not shrink with more data, and its number of generators grows with them (method page)
MZ_DATA = 100


def _applies(view):
    why = _needs("safety", "bounded")(view)
    if why:
        return why
    k = knowledge(view)
    if k.excluded:
        return f"excluded: {k.excluded}"
    if k.polynomial_degree is None:
        return "needs a polynomial entry with a known bound on its degree (eq. (47))"
    if k.w_lo is None:
        return "needs a box bound on the additive noise in state units (Z_w)"
    if not hasattr(view.sets.get("U"), "lo"):
        return "needs a box input set"
    if float(ctx_cells(view)) ** view.n_x > 5e6:
        return "state grid too large for a symbolic abstraction"
    return None


_COMPLEXITY = Complexity(
    (
        ComplexityStep(
            "abstraction",
            "O(|Q| |P| q n_x m_a) for |Q| cells, |P| input points, q = T x (noise generators) "
            "and m_a monomials (times n_x more with the mean value form)",
            None,
            "closed-form interval hull of the product (ddma)",
        ),
        ComplexityStep(
            "synthesis",
            "O(|Q| |P| T) for T rounds of the fixed point",
            None,
            "derived for ddma.safety; T is at most the number of cells",
        ),
    )
)


def _run(view, ctx, mean_value: bool, name: str):
    from ..core.bound.oracles import build_oracle_abstraction
    from .matrix_zonotope_nonlinear import (
        MonomialBasis,
        PolynomialOracle,
        consistent_coefficients,
    )
    from .matrix_zonotope_reachability import noise_zonotope
    from .mixed_monotone import safety_controller

    k = knowledge(view)
    X, U = view.sets["X"], view.sets["U"]
    basis = MonomialBasis.up_to_degree(view.n_x, U.dim, k.polynomial_degree)
    T = max(int(ctx.budget.options.get("mz_data", MZ_DATA)), 2 * len(basis))
    Xd, Ud, Xn = ctx.data(min(T, ctx.budget.n_data))
    W = noise_zonotope((np.asarray(k.w_lo, float), np.asarray(k.w_hi, float)))
    M = consistent_coefficients(Xd, W, basis, Ud, Xn)
    oracle = PolynomialOracle(M, basis, W, mean_value=mean_value)
    cells = int(ctx.budget.cells)
    inputs = input_points(U, int(ctx.budget.options.get("input_cells", cells)))
    abst = build_oracle_abstraction(oracle, X, inputs, [cells] * view.n_x, method_name=name)
    S = view.spec.sets["safe"]
    ctrl = safety_controller(abst, S.lo, S.hi)
    res = CellSet(ctrl)
    metrics = {
        "n_samples": len(Xd),
        "representation_size": int(ctrl.domain.sum()),
        "n_abstract_states": abst.n_states,
        "n_abstract_inputs": abst.n_inputs,
        "n_transitions": abst.n_transitions(),
    }
    notes = (
        f"{len(Xd)} transitions, {len(basis)} monomials of degree <= {k.polynomial_degree}, "
        f"{M.n_generators} generators; {abst.n_inputs} input points; noise bound and degree "
        "from the entry's knowledge, no Jacobian used",
    )
    return Outcome(
        _summary(res.guarantee), res, metrics, "winning cells", notes,
        record=grid_record(abst, view),
    )  # fmt: skip


def _register(mean_value: bool):
    name = "ddma.matrix_zonotope.polynomial" + (".mean_value" if mean_value else "") + ".safety"

    @register(
        name,
        scope=Scope(time=("discrete",)),
        task="invariant_set",
        applies=_applies,
        data_needs=ANY_TRUE_TRANSITIONS,
        sources=[
            Citation(SOURCE, "Lemma 2, Thm. 4, Alg. 5"),
            Citation("meyer2021interval", "Sec. 10.1, eq. (10.2)"),
            Citation("reissig2017feedback", "Def. V.2, Thm. VI.3"),
            Citation("tabuada2009verification", "Thm. 6.6"),
        ],
        parameters={
            "data": f"options['mz_data'], default {MZ_DATA} (at least twice the monomials)",
            "monomials": "all of total degree at most the entry's polynomial_degree",
            "cells": "budget cells per state axis, uniform grid on X",
            "inputs": "options['input_cells'] (default: budget cells) points per input axis, "
            "ends included",
            "noise": "Z_w = the entry's noise box in state units",
        },
        description="Alanwar et al. 2023, Alg. 5 with N = 1 as a successor oracle: interval "
        "hull of the Prop. 2 enclosure of M_Sigma^p h(cell, u) + Z_w per cell and input point"
        + (", cut by its mean value form (ddma)" if mean_value else "")
        + ", grid abstraction, maximal safety controller",
        complexity=_COMPLEXITY,
        version="2",
    )
    def _recipe(view, ctx):
        return _run(view, ctx, mean_value, name)

    return _recipe


for _mv in (False, True):
    _register(_mv)
