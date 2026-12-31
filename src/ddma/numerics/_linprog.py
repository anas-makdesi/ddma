"""A linear program whose "no solution" is asked twice.

The HiGHS inside SciPy 1.15 sometimes stops without an answer, or calls a program with solutions
infeasible, because of its presolve. Where such an answer is passed on, it is only believed when the
solver says so without the presolve too."""

from __future__ import annotations


def linprog_twice(*program, options=None, **kw):
    """:func:`scipy.optimize.linprog` (HiGHS); without a solution once more without presolve."""
    from scipy.optimize import linprog

    options = options or {}
    r = linprog(*program, method="highs", options=options, **kw)
    if r.status in (0, 3):
        return r
    return linprog(*program, method="highs", options={**options, "presolve": False}, **kw)
