"""Systems with a step counter that stops at a horizon (core change "general distance").

Some relations hold only along runs of bounded length and with a precision that depends on
the step: the plant and a reduced model are related along joint runs up to the horizon
:math:`N`, with an output error range :math:`[e^-(k), e^+(k)]` at step :math:`k` (R-0036,
hypothesis (EB_N); R-0038). To state such a relation with the ordinary relation kinds, both
systems carry the step in their state:

.. math:: T^N = \\big(\\{0, \\dots, N\\} \\times X,\\ \\{0\\} \\times X_0,\\ U,\\ \\Delta^N,\\
   \\{0, \\dots, N\\} \\times Y,\\ H^N\\big), \\qquad
   (k, x) \\xrightarrow{u} (k + 1, x') \\iff k < N,\\ x \\xrightarrow{u} x',

with :math:`H^N(k, x) = (k, H(x))`. A state with :math:`k = N` has no successor (the run is
truncated at the horizon), so an alternating simulation between two such systems asks
nothing beyond step :math:`N` (Tabuada 2009, Def. 4.19 and 9.6 quantify over enabled
inputs). A relation pairs states with equal step counts, and a step-indexed precision
(:class:`~ddma.core.PerStep`) is read at the common step by the output match
:class:`~ddma.core.AtStep`. This time augmentation is ddma's construction for these records
(new, design 2026-12-11); the same device is the step counter used as controller state in
R-0036, remark after Theorem 2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .products import product
from .sets import IndexSet

__all__ = ["StepCounted", "with_step_counter"]


@dataclass(frozen=True, eq=False)
class StepCounted:
    """``base`` with a step counter :math:`k \\in \\{0, \\dots, N\\}` in its state, starting at 0
    and stopping at ``horizon`` :math:`N` (see the module docstring).

    States, initial states and outputs are pairs ``(k, x)`` and ``(k, y)`` (the tuple layout of
    :class:`~ddma.core.ProductSet`); inputs, time domain, disturbance and measurement noise are
    those of ``base``. :meth:`step` exists when ``base`` has a point step and raises at the
    horizon."""

    base: Any
    horizon: int
    state_space: Any = field(init=False)
    input_space: Any = field(init=False)
    output_space: Any = field(init=False)
    initial: Any = field(init=False)
    time: Any = field(init=False)
    disturbance: Any = field(init=False)
    measurement_noise: Any = field(init=False)
    name: str = field(init=False)

    def __post_init__(self):
        N = int(self.horizon)
        if N < 0:
            raise ValueError("the horizon must be non-negative")
        b = self.base
        for a in ("state_space", "input_space", "time"):
            if not hasattr(b, a):
                raise TypeError(f"base must be a system record (it has no {a})")
        object.__setattr__(self, "horizon", N)
        steps = IndexSet(N + 1)
        out = getattr(b, "output_space", None)
        out = b.state_space if out is None else out
        init = getattr(b, "initial", None)
        init = b.state_space if init is None else init
        set_ = object.__setattr__
        set_(self, "state_space", product(steps, b.state_space, names=("k", "x")))
        set_(self, "input_space", b.input_space)
        set_(self, "output_space", product(steps, out, names=("k", "y")))
        set_(self, "initial", product(IndexSet(1), init, names=("k", "x")))
        set_(self, "time", b.time)
        set_(self, "disturbance", getattr(b, "disturbance", None))
        set_(self, "measurement_noise", getattr(b, "measurement_noise", None))
        set_(self, "name", f"{getattr(b, 'name', type(b).__name__)} with steps up to {N}")

    def output(self, z):
        """:math:`H^N(k, x) = (k, H(x))`."""
        k, x = z
        return int(k), self.base.output(x)

    def step(self, z, u, w=None):
        """:math:`(k, x) \\mapsto (k + 1, F(x, u, w))` for :math:`k < N`; raises ValueError at
        the horizon (no successor) and when ``base`` has no point step."""
        k, x = z
        if int(k) >= self.horizon:
            raise ValueError(f"no transition at the horizon (step {int(k)} of {self.horizon})")
        f = getattr(self.base, "step", None)
        if f is None:
            raise ValueError(f"{type(self.base).__name__} has no point step")
        return int(k) + 1, np.asarray(f(x, u, w) if w is not None else f(x, u))

    def capabilities(self) -> tuple:
        """None declared: the augmented system offers its base's point step only through
        :meth:`step`."""
        return ()

    def to_dict(self) -> dict:
        """Plain-data form (MATLAB parity)."""
        return {
            "type": "system",
            "class": "StepCounted",
            "name": self.name,
            "horizon": self.horizon,
            "base": self.base.to_dict() if hasattr(self.base, "to_dict") else None,
        }


def with_step_counter(system, horizon: int) -> StepCounted:
    """``system`` with a step counter up to ``horizon`` (:class:`StepCounted`)."""
    return StepCounted(system, int(horizon))
