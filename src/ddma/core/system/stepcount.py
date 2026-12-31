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
inputs; a state with no enabled input imposes nothing, Sec. 1.1). A relation pairs states with
equal step counts, and a step-indexed precision (:class:`~ddma.core.PerStep`) is read at the
common step by the output match :class:`~ddma.core.AtStep`. This time augmentation is ddma's
construction for these records (new, design 2026-12-11); the same device is the step counter
used as controller state in R-0036, remark after Theorem 2.

**What the relation carries of R-0036 [elementary].** Under (EB_N), with the reduced model's
initial states :math:`\\pi(X_0)`, the joint-run relation :math:`R_k = \\{((k, \\hat x), (k, x))\\}`
(a joint run of length :math:`k` ends at :math:`(x, \\hat x)`) with the same-input interface is
a relation from the model's :math:`T^N` to the plant's (the model is alternatingly
simulated by the plant), output match
``AtStep(Deviation())`` and precision ``PerStep`` of :math:`[e^-(k), e^+(k)]`: condition 2 is
(EB_N), condition 3 extends the joint run with :math:`u_c = u_a`. The generic transfer of an
alternating simulation gives a controller that may measure the plant and starts from related
initial pairs; the stronger guarantees of R-0036, Theorem 1 (no measurement after step 0, every
:math:`x_0` with :math:`\\pi(x_0) \\in D_0`) rest on the same-input interface and on the graph
of :math:`\\pi` at step 0, and R-0038's input constraint (the applied input stays in
:math:`U`) is not encoded by the relation: those stay with R-0036 and R-0038.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..geometry.products import product
from ..geometry.sets import IndexSet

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
    noise: Any = field(init=False)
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
        set_(self, "noise", getattr(b, "noise", None))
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
