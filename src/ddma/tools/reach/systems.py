"""Oracles and grid abstractions for core continuous-time system records."""

from __future__ import annotations

from .expressions import VectorFieldExpression

__all__ = ["known_expression", "oracle_from_system", "abstraction_from_system"]

#: relative tolerance of the check of an expression against the system's vector field
CHECK_TOL = 1e-9


def _bicycle():
    # vehicle_maze.dynamics: the bicycle of [reissig2017feedback], Sec. IX-A, plus w
    a = "atan(tan(u2) / 2)"
    s = f"u1 / cos({a})"
    return VectorFieldExpression(
        (f"{s} * cos({a} + x3) + w1", f"{s} * sin({a} + x3) + w2", "u1 * tan(u2) + w3"),
        n_u=2,
        n_w=3,
    )


def known_expression(f):
    """The :class:`VectorFieldExpression` of a vector field shipped with ddma's benchmarks
    (``f(x, u, w)``), or None. Known so far: the bicycle of the vehicle maze entries
    (``ddma.benchmarks.vehicle_maze.dynamics``)."""
    from ...benchmarks import vehicle_maze

    if f is vehicle_maze.dynamics:
        return _bicycle()
    return None


def _field_for(system, field):
    from ...core.system.timedomain import is_continuous_time

    if not is_continuous_time(getattr(system, "time", None)):
        raise ValueError("needs a continuous-time system record (ContinuousTimeSystem)")
    f = system.vector_field
    if field is None:
        field = known_expression(f)
        if field is None:
            raise ValueError(
                "the tools need the vector field as expressions: pass field="
                "VectorFieldExpression(...) for this system"
            )
    n_w = int(getattr(system, "n_w", 0) or 0)
    if field.n_x != system.n_x or field.n_u != system.n_u or field.n_w != n_w:
        raise ValueError(
            f"the expression has sizes (n_x, n_u, n_w) = ({field.n_x}, {field.n_u}, "
            f"{field.n_w}), the system ({system.n_x}, {system.n_u}, {n_w})"
        )
    return field


def oracle_from_system(system, tool: str, tau: float, *, field=None, check_box=None, **kw):
    """A :class:`CORAOracle` (``tool="cora"``) or :class:`JuliaReachOracle`
    (``tool="juliareach"``) for the core continuous-time record ``system`` over the period
    ``tau``, with the system's disturbance box ``W``. ``field`` defaults to the known
    expression of the system's vector field (:func:`known_expression`). When ``check_box``
    (a Box of states) is given, the expression is compared with ``system.vector_field`` at
    random points of it, the input space and ``W``, and a difference above
    :data:`CHECK_TOL` raises. Other keywords go to the oracle."""
    from .cora import CORAOracle
    from .juliareach import JuliaReachOracle

    field = _field_for(system, field)
    dist = getattr(system, "disturbance", None)
    W = None if dist is None else dist.support
    if check_box is not None:
        U = system.input_space
        kwd = {}
        if field.n_w:
            if W is None:
                raise ValueError("the system has a disturbance input but no disturbance box")
            kwd = {"w_lo": W.lo, "w_hi": W.hi}
        err = field.check(
            system.vector_field, check_box.lo, check_box.hi, u_lo=U.lo, u_hi=U.hi, **kwd
        )
        if not err <= CHECK_TOL:
            raise ValueError(
                f"the expression differs from the system's vector field (relative {err:.2e})"
            )
    cls = {"cora": CORAOracle, "juliareach": JuliaReachOracle}.get(tool.lower())
    if cls is None:
        raise ValueError("tool must be 'cora' or 'juliareach'")
    return cls(field, tau, W, **kw)


def abstraction_from_system(
    system, tool: str, tau: float, X, inputs, cells, *, field=None, cells_may_leave_X=False, **kw
):
    """Grid abstraction of the time-``tau`` sampled ``system`` from the tool's oracle
    (:func:`ddma.core.bound.oracles.build_oracle_abstraction`), related to the sampled system
    ``system.discretize(tau)`` by a feedback refinement relation;
    ``.as_abstraction()`` gives the core :class:`ddma.core.Abstraction` record. The
    oracle is in ``.oracle``."""
    from ...core.bound.oracles import build_oracle_abstraction

    if tool.lower() == "juliareach":  # discretize holds w constant over each period
        kw.setdefault("constant_disturbance", True)
    oracle = oracle_from_system(system, tool, tau, field=field, check_box=X, **kw)
    abst = build_oracle_abstraction(
        oracle,
        X,
        inputs,
        cells,
        cells_may_leave_X=cells_may_leave_X,
        system=system.discretize(tau),
        method_name=f"ddma.reach_tools.{tool.lower()}",
    )
    abst.oracle = oracle
    return abst
