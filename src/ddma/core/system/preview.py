"""Changes that are announced in advance: preview automata (theory register R-0409).

A car sees the hill before it is on it, a machine reports that it will change its tool in two
steps. The system then has several modes, somebody else picks the mode, and a **notice** comes
some steps before the mode changes. :class:`PreviewAutomaton` writes down what is promised about
the changes (`liu2019safety`, Def. 1):

- which mode can follow which: the pairs :math:`(m, m')` of ``notice``;
- the notice :math:`a_{mm'}`: the change from :math:`m` to :math:`m'` is announced at least so many
  steps ahead (the source: an interval of possible notices);
- the least stay :math:`h_m`: a mode that was entered lasts at least :math:`h_m` steps.

Time runs in steps. At step :math:`t` the controller sees the state :math:`x_t`, the mode
:math:`m_t` and any notice, then picks :math:`u_t`, and :math:`x_{t+1} = f_{m_t}(x_t, u_t, w_t)`.
"In :math:`l` steps the mode is :math:`m'`", heard at step :math:`t`, means :math:`m_{t+l-1} = m`
and :math:`m_{t+l} = m'`. A notice of 0 steps is no notice: the new mode is seen when it is there.

:class:`PreviewWatch` follows a run. It tells what is known now (:class:`PreviewPhase`) and raises
:class:`PreviewBroken` when a promise is broken, because nothing is proven from then on.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from .modes import Modes

__all__ = ["PreviewAutomaton", "PreviewBroken", "PreviewPhase", "PreviewWatch"]


def _whole(v, what: str, least: int, inf: bool = False):
    """``v`` as a whole number of steps of at least ``least`` (``inf``: or infinity)."""
    if inf and v == math.inf:
        return math.inf
    if isinstance(v, bool) or v != v or v in (math.inf, -math.inf) or int(v) != v or v < least:
        raise ValueError(f"{what} must be a whole number of steps, at least {least}, got {v!r}")
    return int(v)


@dataclass(frozen=True, eq=False)
class PreviewAutomaton:
    """What is promised about the changes of the mode (module docstring).

    ``modes``: a :class:`~ddma.core.Modes`, a number of modes or their names. ``notice``: for each
    change that can happen, ``(from, to)``, the least number of steps it is announced ahead, or
    ``(least, most)`` when a notice more than ``most`` steps ahead would be a mistake. A pair that
    is not listed can't happen; a mode that nothing leaves is kept for ever once it is entered.
    ``stay``: the least number of steps in a mode, one for all or one per mode (at least 1).

    >>> notice = {("flat", "hill"): 2, ("hill", "flat"): 0}
    >>> road = PreviewAutomaton(["flat", "hill"], notice, stay=5)
    >>> road.targets("flat"), road.least_notice("flat", "hill"), road.least_stay("flat")
    ((1,), 2, 5)
    """

    modes: Any
    notice: Mapping
    stay: Any = 1

    def __post_init__(self):
        modes = self.modes if isinstance(self.modes, Modes) else Modes(self.modes)
        object.__setattr__(self, "modes", modes)
        notice = {}
        for (i, j), a in dict(self.notice).items():
            i, j = modes.index(i), modes.index(j)
            if i == j:
                raise ValueError(f"a change from mode {modes.name(i)} to itself is no change")
            if (i, j) in notice:
                raise ValueError(f"two notices for the change {modes.name(i)} to {modes.name(j)}")
            lo, hi = a if np.ndim(a) else (a, math.inf)
            lo, hi = _whole(lo, "a notice", 0), _whole(hi, "a notice", 0, inf=True)
            if hi < lo:
                raise ValueError(f"the notice ({lo}, {hi}) has its ends the wrong way round")
            notice[i, j] = (lo, hi)
        object.__setattr__(self, "notice", MappingProxyType(dict(sorted(notice.items()))))
        stay = np.ravel(np.asarray(self.stay, dtype=object))
        if stay.size not in (1, modes.n):
            raise ValueError(f"stay needs one number, or one per mode ({modes.n})")
        stay = np.broadcast_to(stay, (modes.n,))
        # a mode that is never left: any promise about its stay holds
        stay = tuple(_whole(s, "stay", 1, inf=not self.targets(m)) for m, s in enumerate(stay))
        object.__setattr__(self, "stay", stay)

    def __reduce__(self):
        return type(self), (self.modes, dict(self.notice), self.stay)

    def targets(self, mode) -> tuple:
        """The modes that can follow ``mode``."""
        m = self.modes.index(mode)
        return tuple(j for i, j in self.notice if i == m)

    def least_notice(self, mode, to) -> int:
        """The number of steps by which the change from ``mode`` to ``to`` is announced at
        least."""
        return self.notice[self.modes.index(mode), self.modes.index(to)][0]

    def least_stay(self, mode) -> float:
        """The least number of steps in ``mode`` that follows from the promises: ``stay``, or the
        shortest notice when that is longer (a notice for the next change comes after the last
        change). ``math.inf`` for a mode that is never left."""
        m = self.modes.index(mode)
        nxt = self.targets(m)
        return max(self.stay[m], min(self.notice[m, j][0] for j in nxt)) if nxt else math.inf

    def without_notice(self) -> PreviewAutomaton:
        """The same changes, never announced: what the controller can do when it only sees the
        present mode."""
        return PreviewAutomaton(self.modes, dict.fromkeys(self.notice, (0, 0)), self.stay)

    def watch(self, *, entered: bool = True) -> PreviewWatch:
        """A :class:`PreviewWatch` for one run. ``entered=False``: the run starts in the middle of
        a mode, which may change at any time the notices allow. With the first call a notice may
        then be shorter than promised, because it may have come before the run."""
        return PreviewWatch(self, entered)

    def sample(self, rng, steps: int, start=0, *, eager: float = 0.5) -> tuple:
        """A random run of the modes that keeps the promises: ``(modes, notices)``, each with
        ``steps`` entries; ``notices[t]`` is ``(mode, in how many steps)`` or None. ``eager``: the
        chance per step that the next change is not put off any further (1: every change comes as
        early as it can, with the shortest notice)."""
        m, modes, notices = self.modes.index(start), [], []
        while len(modes) < steps:
            nxt = self.targets(m)
            if not nxt:
                n, told, j = steps - len(modes), None, None
            else:
                j = int(rng.choice(nxt))
                lo, hi = self.notice[m, j]
                n = max(self.stay[m], lo) + int(rng.geometric(eager)) - 1
                told = lo if eager >= 1 else int(rng.integers(lo, min(hi, n) + 1))
            said = [None] * n
            if told:
                said[n - told] = (j, told)
            modes += [m] * n
            notices += said
            m = j
        return modes[:steps], notices[:steps]

    def to_dict(self) -> dict:
        """Plain-data form (None: no limit)."""

        def plain(v):
            return None if v == math.inf else v

        return {
            "type": "preview_automaton",
            "modes": self.modes.to_dict(),
            "notice": [[i, j, lo, plain(hi)] for (i, j), (lo, hi) in self.notice.items()],
            "stay": [plain(s) for s in self.stay],
        }


class PreviewBroken(RuntimeError):
    """A change of the mode, or a notice, that the promises rule out."""


@dataclass(frozen=True)
class PreviewPhase:
    """What is known at a step: the ``mode``, how many steps it still lasts at least (``left``,
    this one counted; at 0 and 1 it can change with the next step unless a notice is due), and
    the notice if there is one: the mode is ``next_mode`` in ``steps`` steps."""

    mode: int
    left: float
    next_mode: int | None = None
    steps: int | None = None


@dataclass(eq=False)
class PreviewWatch:
    """Follows the mode and the notices of one run and checks them against the promises."""

    preview: PreviewAutomaton
    entered: bool = True
    phase: PreviewPhase | None = field(default=None, init=False)

    def reset(self, *, entered: bool | None = None) -> None:
        """Forget the run; ``entered`` as in :meth:`PreviewAutomaton.watch` (None: as before)."""
        self.phase = None
        self.entered = self.entered if entered is None else entered

    def see(self, mode, notice=None) -> PreviewPhase:
        """What is seen at the next step: its ``mode`` and a new notice ``(mode, steps)``, if one
        comes now. The first call starts the run, with a mode that has just been entered (unless
        ``entered`` is False). A notice is given once; it stands until the change."""
        phase = self._mode(self.preview.modes.index(mode))
        if notice is not None:
            phase = self._notice(phase, *notice)
        self.phase = phase
        return phase

    def _mode(self, m: int) -> PreviewPhase:
        P, old, name = self.preview, self.phase, self.preview.modes.name
        if old is None:
            return PreviewPhase(m, P.least_stay(m) if self.entered else 0)
        if old.next_mode is not None:
            steps = old.steps - 1
            want = old.next_mode if steps == 0 else old.mode
            if m != want:
                raise PreviewBroken(
                    f"mode {name(old.next_mode)} was announced in {old.steps} steps; one step "
                    f"later the mode is {name(m)}"
                )
            if steps:
                return PreviewPhase(m, max(old.left - 1, 0), old.next_mode, steps)
            return PreviewPhase(m, P.least_stay(m))
        if m == old.mode:
            return PreviewPhase(m, max(old.left - 1, 0))
        if (old.mode, m) not in P.notice:
            raise PreviewBroken(f"mode {name(m)} can't follow mode {name(old.mode)}")
        if P.notice[old.mode, m][0] > 0:
            raise PreviewBroken(f"the change from {name(old.mode)} to {name(m)} was not announced")
        if old.left > 1:
            raise PreviewBroken(f"mode {name(old.mode)} was left too early")
        return PreviewPhase(m, P.least_stay(m))

    def _notice(self, phase: PreviewPhase, to, steps) -> PreviewPhase:
        P, name = self.preview, self.preview.modes.name
        to, steps = P.modes.index(to), _whole(steps, "a notice", 1)
        if phase.next_mode is not None:
            raise PreviewBroken("a second notice before the announced change")
        if (phase.mode, to) not in P.notice:
            raise PreviewBroken(f"mode {name(to)} can't follow mode {name(phase.mode)}")
        lo, hi = P.notice[phase.mode, to]
        if self.phase is None and not self.entered:
            lo = 1
        if not lo <= steps <= hi:
            raise PreviewBroken(f"a notice of {steps} steps; promised were {lo} to {hi}")
        if steps < phase.left:
            raise PreviewBroken(f"mode {name(phase.mode)} would be left too early")
        return PreviewPhase(phase.mode, phase.left, to, steps)
