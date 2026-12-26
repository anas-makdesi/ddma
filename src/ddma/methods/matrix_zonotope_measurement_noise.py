"""Data-driven reachability from noisy measurements (Alanwar, Koch, Allgöwer and Johansson,
IEEE TAC 68(5), 2023, Sec. IV-C; roadmap M3.3): Propositions 3 and 4 and Algorithm 4.

The states of the unknown linear system are measured with an error,

.. math:: x(k+1) = A_{tr} x(k) + B_{tr} u(k) + w(k), \\qquad y(k) = x(k) + v(k),
          \\qquad w(k) \\in \\mathcal{Z}_w, \\; v(k) \\in \\mathcal{Z}_v

([alanwar2023datadriven], eq. (37)). The data are :math:`Y_-, U_-, Y_+` (columns
:math:`y(k), u(k), y(k+1)`), and they satisfy
:math:`Y_+ = [A_{tr}\\ B_{tr}] [Y_-; U_-] + W_- + O` with the measurement term
:math:`O = V_+ - A_{tr} V_-` (Prop. 3's proof). Two routes:

- **With a bound on O (Assumption 1), a guarantee.** :func:`consistent_models_measured`
  (Prop. 3, eq. (39)) and :func:`consistent_models_measured_constrained` (Prop. 4, eq. (41))
  are the model sets of Algs. 1 and 2 with the noise :math:`\\mathcal{M}_w + \\mathcal{M}_o`;
  :func:`~ddma.methods.matrix_zonotope_reachability.reachable_sets` propagates them, and
  :func:`~ddma.methods.matrix_zonotope_reachability.with_side_information` may cut them
  further. The source gives no way to find the bound without knowing
  :math:`A_{tr}`; :func:`measurement_error_zonotope` builds it from the matrix itself (as the
  source's example does) or from any interval or matrix zonotope that contains it.
- **Without it (Alg. 4), no guarantee.** :func:`practical_model` fits a least-squares model
  :math:`\\tilde M` and reads the spread of its residuals as the set
  :math:`\\mathcal{Z}_{AV}`; :func:`practical_reachable_sets` propagates both. The source calls
  it a practical approach and states the condition under which it is an over-approximation
  (Remark 6); neither the source nor ddma checks it, so the result carries it as an
  assumption that is not certified.

Theory register: R-0093 (Props. 3-4 published; the bound on O from a set of matrices is
elementary).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core import (
    Assumption,
    Citation,
    ConstrainedMatrixZonotope,
    Guarantee,
    MatrixZonotope,
    ReachSetInclusion,
    Zonotope,
)
from .matrix_zonotope_reachability import (
    SOURCE,
    DataDrivenReach,
    _as_set,
    _describe,
    _input_set,
    constrained_models_from_regressor,
    data_columns,
    models_from_regressor,
    noise_zonotope,
    right_inverse,
)

__all__ = [
    "PracticalModel",
    "consistent_models_measured",
    "consistent_models_measured_constrained",
    "measured_columns",
    "measurement_error_zonotope",
    "practical_model",
    "practical_reachable_sets",
]

_NAMES = {"name": "[Y_-; U_-]", "rows": "n_x + n_u"}


def measured_columns(data, inputs=None, successors=None):
    """The data matrices :math:`(Y_-, U_-, Y_+)` of the source (Sec. IV-C), one column per
    transition: from the measured outputs of a :class:`~ddma.core.TransitionData`
    (``outputs`` and ``successor_outputs``, which must measure every state) or from its
    states when the record says that they were read with an error, or from three
    arrays ``data, inputs, successors`` with one transition per row. A record without
    measured outputs is refused: its states are exact, and Algs. 1-3 use them better."""
    if inputs is None and successors is None and hasattr(data, "successor_outputs"):
        if data.has_states and not data.sampling.exact_states:
            return data_columns(*data.readings())
        if data.outputs is None or data.successor_outputs is None:
            raise ValueError(
                "the record holds no measured outputs (outputs and successor_outputs); for "
                "exact states use ddma.methods.matrix_zonotope_reachability"
            )
        if data.has_states and data.outputs.shape[1] != data.n_x:
            raise ValueError(
                f"y = x + v (eq. (37)) measures every state: got {data.outputs.shape[1]} "
                f"outputs for {data.n_x} states"
            )
        return data_columns(data.outputs, data.inputs, data.successor_outputs)
    return data_columns(data, inputs, successors)


def measurement_error_zonotope(V, A) -> Zonotope:
    """A zonotope :math:`\\mathcal{Z}_o` that contains :math:`v^+ - A_{tr} v` for all
    :math:`v, v^+ \\in \\mathcal{Z}_v`: a bound on every column of
    :math:`O = V_+ - A_{tr} V_-`, as Assumption 1 of [alanwar2023datadriven] asks.

    ``V``: :math:`\\mathcal{Z}_v` (see
    :func:`~ddma.methods.matrix_zonotope_reachability.noise_zonotope`). ``A``: what is known
    of :math:`A_{tr}`:

    - the matrix itself: :math:`\\mathcal{Z}_v + (-A) \\mathcal{Z}_v`, whose noise matrices are
      the source's :math:`\\mathcal{M}_v - A_{tr} \\mathcal{M}_v` (Sec. VI-A);
    - a pair ``(A_lo, A_hi)`` of entrywise bounds, or a :class:`~ddma.core.MatrixZonotope`
      that contains it: :math:`\\mathcal{Z}_v + (-\\mathcal{A}) \\mathcal{Z}_v` with the product
      enclosed by Prop. 2 [elementary: a superset of the set for the true matrix].

    The columns are bounded one by one, so the fact that :math:`v(k+1)` is both in
    :math:`V_+` and in the next column of :math:`V_-`, or that all columns share one
    :math:`A_{tr}`, is not used."""
    if isinstance(A, ConstrainedMatrixZonotope):
        S = A
    elif isinstance(A, tuple):
        lo, hi = (np.atleast_2d(np.asarray(a, float)) for a in A)
        if lo.shape != hi.shape or np.any(lo > hi):
            raise ValueError("A must be a pair (A_lo, A_hi) of equal shapes with A_lo <= A_hi")
        r = (hi - lo) / 2
        G = np.zeros((r.size,) + r.shape)
        for q, ij in enumerate(np.ndindex(r.shape)):
            G[(q, *ij)] = r[ij]
        S = MatrixZonotope((lo + hi) / 2, G[r.reshape(-1) > 0])
    else:
        S = MatrixZonotope(np.atleast_2d(np.asarray(A, float)))
    n = S.shape[0]
    if S.shape != (n, n):
        raise ValueError(f"A must be square, got shape {S.shape}")
    if S.n_constraints:
        raise ValueError("give a matrix zonotope without constraints (or an interval matrix)")
    Zv = noise_zonotope(V, n)
    if Zv.dim != n:
        raise ValueError(f"the measurement noise must live in R^{n}, got dimension {Zv.dim}")
    return Zv.minkowski_sum(S.times(Zv).reflect())


def _error_matrices(O, n: int, T: int):  # noqa: E741 - the source's symbol
    """(matrix zonotope M_o, its plain-data description) from a zonotope that bounds every
    column, or from a matrix zonotope of (n, T) matrices (Assumption 1)."""
    if isinstance(O, ConstrainedMatrixZonotope):
        if O.shape != (n, T):
            raise ValueError(f"M_o must hold ({n}, {T}) matrices, got {O.shape}")
        if O.n_constraints:
            raise ValueError("M_o must be a matrix zonotope without constraints (Assumption 1)")
        return O, {"matrices": {k: v for k, v in O.to_dict().items() if k != "annotations"}}
    Zo = noise_zonotope(O, n)
    if Zo.dim != n:
        raise ValueError(f"the bound on O must live in R^{n}, got dimension {Zo.dim}")
    return MatrixZonotope.from_zonotope_columns(Zo, T), {"columns": _describe(Zo)}


def _measured(data, W, O, inputs, successors, build, proposition: str, **kw):  # noqa: E741
    Ym, Um, Yp = measured_columns(data, inputs, successors)
    n, T = Ym.shape
    Zw = noise_zonotope(W, n)
    Mo, bound = _error_matrices(O, n, T)
    noise = MatrixZonotope.from_zonotope_columns(Zw, T).minkowski_sum(Mo)
    out = build(np.vstack([Ym, Um]), Yp, noise, **kw, **_NAMES)
    out.annotations = {
        "algorithm": f"P{proposition}",
        "data_noise": _describe(Zw),
        "measurement": {"proposition": proposition, **bound},
    }
    return out


def consistent_models_measured(data, W, O, inputs=None, successors=None):  # noqa: E741
    """The matrix zonotope :math:`\\mathcal{M}_{\\tilde\\Sigma} = (Y_+ - \\mathcal{M}_o -
    \\mathcal{M}_w) [Y_-; U_-]^\\dagger` ([alanwar2023datadriven], Prop. 3, eq. (39)), which
    contains the true :math:`[A_{tr}\\ B_{tr}]` when Assumption 1 holds.

    ``data``: a :class:`~ddma.core.TransitionData` with measured outputs, or the
    measurements (rows; then ``inputs`` and ``successors`` too, see
    :func:`measured_columns`); ``W``: :math:`\\mathcal{Z}_w`; ``O``: the bound on
    :math:`O = V_+ - A_{tr} V_-`, a zonotope for every column (from
    :func:`measurement_error_zonotope`) or a matrix zonotope :math:`\\mathcal{M}_o` of
    ``(n_x, T)`` matrices. Raises ``ValueError`` when :math:`[Y_-; U_-]` lacks full row
    rank. Use the result with
    :func:`~ddma.methods.matrix_zonotope_reachability.reachable_sets` (eq. (38)); the sets
    contain the states :math:`x(k)`, not the measurements."""
    return _measured(data, W, O, inputs, successors, models_from_regressor, "3")


def consistent_models_measured_constrained(
    data,
    W,
    O,  # noqa: E741
    inputs=None,
    successors=None,
    *,
    compress: bool = True,
) -> ConstrainedMatrixZonotope:
    """The constrained matrix zonotope :math:`\\mathcal{N}_{\\tilde\\Sigma}`
    ([alanwar2023datadriven], Prop. 4, eqs. (41)-(43)): :func:`consistent_models_measured`
    cut by :math:`(Y_+ - W_- - O) K = 0`, :math:`K` a basis of the kernel of
    :math:`[Y_-; U_-]`. The arguments are the same; ``compress`` and the refusal of data that
    no noise explains are those of
    :func:`~ddma.methods.matrix_zonotope_reachability.consistent_models_constrained`.

    The models are :math:`(Y_+ - C - \\sum_i \\beta_i G^{(i)}) [Y_-; U_-]^\\dagger` with the
    factors of the constraints, so their generators are
    :math:`-G^{(i)} [Y_-; U_-]^\\dagger`. The authors' code
    (``examples-cmz/b_linearDT_measnoise.m``) has the opposite sign relative to its
    constraints; its set misses the true model on their own data (finding F-238)."""
    return _measured(
        data, W, O, inputs, successors, constrained_models_from_regressor, "4", compress=compress
    )


# ----------------------------------------------------------------------------- Algorithm 4


@dataclass
class PracticalModel:
    """What Alg. 4 of [alanwar2023datadriven] learns from noisy measurements (lines 2-5).

    - ``matrix``: the least-squares model :math:`\\tilde M` (n_x, n_x + n_u);
    - ``mismatch``: the zonotope :math:`\\mathcal{Z}_{AV}`, meant to contain
      :math:`\\Delta \\tilde M (y, u) - A_{tr} v` (model mismatch and measurement term);
    - ``W``, ``V``: the noise zonotopes :math:`\\mathcal{Z}_w`, :math:`\\mathcal{Z}_v`.
    """

    matrix: np.ndarray
    mismatch: Zonotope
    W: Zonotope
    V: Zonotope

    def step(self, R, U, *, inflate: bool = True) -> Zonotope:
        """Line 7: :math:`\\tilde M ((\\mathcal{R} + \\mathcal{Z}_v) \\times \\mathcal{U}) +
        \\mathcal{Z}_{AV} + \\mathcal{Z}_w` (exact for zonotopes). ``inflate=False`` leaves
        out :math:`\\mathcal{Z}_v`, as the authors' code does in the first step."""
        R, U = _as_set(R), _input_set(U, 0)
        if inflate:
            R = R.minkowski_sum(self.V)
        out = R.cartesian_product(U).linear_map(self.matrix)
        return out.minkowski_sum(self.mismatch).minkowski_sum(self.W)


def practical_model(data, W, V, inputs=None, successors=None) -> PracticalModel:
    """Lines 2-5 of Alg. 4 ([alanwar2023datadriven], Sec. IV-C, eqs. (44)-(46)): the
    least-squares model :math:`\\tilde M = (Y_+ - C_{\\mathcal{M}_v} - C_{\\mathcal{M}_w})
    [Y_-; U_-]^\\dagger`, the box :math:`[\\underline{AV}, \\overline{AV}]` of its residuals
    :math:`Y_+ - \\tilde M [Y_-; U_-]` over the data, and :math:`\\mathcal{Z}_{AV} =
    [\\underline{AV}, \\overline{AV}] - \\mathcal{Z}_w - \\mathcal{Z}_v` (Minkowski sum with the
    reflected sets).

    ``data`` as in :func:`consistent_models_measured`; ``W``, ``V``: the noise zonotopes."""
    Ym, Um, Yp = measured_columns(data, inputs, successors)
    n = Ym.shape[0]
    Zw, Zv = noise_zonotope(W, n), noise_zonotope(V, n)
    H = np.vstack([Ym, Um])
    M = (Yp - (Zv.center + Zw.center)[:, None]) @ right_inverse(H, **_NAMES)
    res = Yp - M @ H
    lo, hi = res.min(axis=1), res.max(axis=1)
    box = Zonotope((lo + hi) / 2, np.diag((hi - lo) / 2))
    Z = box.minkowski_sum(Zw.reflect()).minkowski_sum(Zv.reflect())
    return PracticalModel(M, Z, Zw, Zv)


def practical_reachable_sets(
    model: PracticalModel, X0, U, steps: int, *, order=None, method: str = "girard"
) -> DataDrivenReach:
    """Alg. 4, lines 6-8 ([alanwar2023datadriven]): :math:`\\tilde{\\mathcal{R}}_0 =
    \\mathcal{X}_0`, :math:`\\tilde{\\mathcal{R}}_{k+1} = \\tilde M ((\\tilde{\\mathcal{R}}_k +
    \\mathcal{Z}_v) \\times \\mathcal{U}_k) + \\mathcal{Z}_{AV} + \\mathcal{Z}_w`, reduced to
    ``order`` when given. ``X0`` and ``U`` as in
    :func:`~ddma.methods.matrix_zonotope_reachability.reachable_sets` (zonotopes, boxes or
    points).

    **No guarantee from the data alone** (Remark 6): the returned
    :class:`~ddma.core.ReachSetInclusion` rests on the assumption that
    :math:`\\mathcal{Z}_{AV}` covers the mismatch at the states and inputs of the analysis,
    which is marked as not certified. It suffices for the induction step: with it,
    :math:`x^+ = \\tilde M (x + v, u) + [\\Delta \\tilde M (x + v, u) - A_{tr} v] + w` lies in
    the next set (R-0093, item 4). Remark 6 states a condition on the data instead."""
    import time

    if int(steps) < 0:
        raise ValueError("steps must be >= 0")
    R = _as_set(X0)
    if not isinstance(R, Zonotope):
        raise ValueError("Alg. 4 propagates zonotopes: give X0 as a zonotope, box or point")
    sets = [R]
    t0 = time.perf_counter()
    for k in range(int(steps)):
        nxt = model.step(sets[-1], _input_set(U, k))
        sets.append(nxt if order is None else nxt.reduce(order, method=method))
    elapsed = time.perf_counter() - t0
    g = Guarantee(
        ReachSetInclusion(horizon=int(steps)),
        assumptions=(
            Assumption(
                name="linear_system",
                statement="x(k+1) = A_tr x(k) + B_tr u(k) + w(k) with unknown A_tr, B_tr "
                "(eq. (37))",
                certified=False,
                source=Citation(SOURCE, "eq. (37)"),
            ),
            Assumption(
                name="disturbance_bounds",
                statement="w(k) in Z_w for every step of the analysis",
                parameters=_describe(model.W),
                source=Citation(SOURCE, "Sec. II-B"),
            ),
            Assumption(
                name="mismatch_covered",
                statement="for every x in R_k and u in U_k some v in Z_v has (M_tr - M)(x + v, "
                "u) - A_tr v in Z_AV, where M_tr = [A_tr B_tr] and M is the fitted model: the "
                "residuals of the data show the largest mismatch (Remark 6); not "
                "checked",
                origin="estimated",
                certified=False,
                parameters=_describe(model.mismatch),
                source=Citation(SOURCE, "Remark 6"),
            ),
        ),
        sources=(Citation(SOURCE, "Alg. 4, Remark 6"),),
        results=("R-0093",),
        note=f"Algorithm 4 of {SOURCE}: a practical approach without a formal guarantee",
    )
    return DataDrivenReach(
        sets,
        model,
        guarantee=g,
        info={"order": order, "method": method, "algorithm": "4", "seconds": elapsed},
    )
