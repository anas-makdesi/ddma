"""Which readings may get lost: loss patterns as finite automata.

A sensor sends one reading per step and some readings never arrive. "Never more than two in a
row" and "at most 2 of any 4" are **loss patterns**: a finite automaton whose state records
what the controller must remember about past losses, and which says in each state whether the
next reading may be lost. This is how Yang and Ozay 2021 ([yang2021missing], Assumption 1 and
Sec. 4) describe missing measurements; a controller of ddma keeps the automaton's state as part
of its memory (:mod:`ddma.core.controller.knowledge`, :mod:`ddma.methods.late_readings`; theory
register R-0266).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = ["ReadingLosses"]


@dataclass(frozen=True)
class ReadingLosses:
    """A loss pattern: a deterministic automaton over "arrived" and "lost".

    - ``arrived[j]``: the state after a reading that arrives in state ``j``;
    - ``lost[j]``: the state after a reading that is lost, or -1 when none can be lost in
      state ``j``;
    - ``start``: the state after the first reading, which always arrives ([yang2021missing],
      Assumption 1 (i)).

    A reading can arrive in every state (Assumption 1 (ii)). The source also bounds the losses
    in a row (iii); here the pattern may allow losses for ever, and :attr:`most_in_a_row` is
    then None. Use :meth:`none`, :meth:`in_a_row` or
    :meth:`in_window`, or give an automaton of your own."""

    arrived: tuple
    lost: tuple
    start: int = 0
    name: str = field(default="own pattern", compare=False)

    def __post_init__(self):
        a = tuple(int(v) for v in self.arrived)
        b = tuple(int(v) for v in self.lost)
        n = len(a)
        if n == 0 or len(b) != n:
            raise ValueError("arrived and lost need one entry per state, at least one state")
        if min(a) < 0 or max(a) >= n:
            raise ValueError("a reading must be able to arrive in every state (arrived >= 0)")
        if min(b) < -1 or max(b) >= n:
            raise ValueError(f"lost holds states 0..{n - 1}, or -1 where nothing can be lost")
        if not 0 <= int(self.start) < n:
            raise ValueError(f"start must be a state 0..{n - 1}")
        object.__setattr__(self, "arrived", a)
        object.__setattr__(self, "lost", b)
        object.__setattr__(self, "start", int(self.start))

    @property
    def n_states(self) -> int:
        """Number of states of the automaton."""
        return len(self.arrived)

    @property
    def most_in_a_row(self):
        """The most readings that can be lost in a row (None: no bound)."""
        depth = [0] * self.n_states
        for _ in range(self.n_states + 1):  # longest path along the "lost" edges
            new = [0 if t < 0 else 1 + depth[t] for t in self.lost]
            if new == depth:
                return max(depth)
            depth = new
        return None

    @classmethod
    def none(cls) -> "ReadingLosses":
        """Every reading arrives."""
        return cls((0,), (-1,), name="no reading lost")

    @classmethod
    def in_a_row(cls, most: int) -> "ReadingLosses":
        """At most ``most`` readings lost in a row."""
        n = int(most)
        if n != most or n < 0:
            raise ValueError("most must be an integer >= 0")
        return cls(
            (0,) * (n + 1),
            tuple(range(1, n + 1)) + (-1,),
            name=f"at most {n} lost in a row",
        )

    @classmethod
    def in_window(cls, most: int, window: int) -> "ReadingLosses":
        """At most ``most`` readings lost among any ``window`` in a row (the
        "(window, most)-firm" pattern of [yang2021missing], Sec. 3). The state is what
        happened to the last ``window - 1`` readings."""
        m, k = int(most), int(window)
        if m != most or k != window or not 0 <= m < k:
            raise ValueError("needs integers 0 <= most < window")
        index = {(0,) * (k - 1): 0}
        words, arrived, lost = list(index), [], []
        i = 0
        while i < len(words):
            w = words[i]
            i += 1
            for flag, out in ((0, arrived), (1, lost)):
                if flag and sum(w) + 1 > m:
                    out.append(-1)
                    continue
                nxt = (w + (flag,))[1:]
                if nxt not in index:
                    index[nxt] = len(words)
                    words.append(nxt)
                out.append(index[nxt])
        return cls(tuple(arrived), tuple(lost), name=f"at most {m} lost of any {k}")

    def draw(self, state: int, rng, share: float = 0.5) -> tuple:
        """``(is_lost, next state)``: lose the next reading with probability ``share`` where the
        pattern allows it (for simulations)."""
        is_lost = self.lost[state] >= 0 and bool(rng.random() < share)
        return is_lost, (self.lost if is_lost else self.arrived)[state]

    def allows(self, flags) -> bool:
        """Whether a sequence of readings after the first (True or 1: lost) fits the pattern."""
        j = self.start
        for f in np.ravel(flags):
            j = (self.lost if f else self.arrived)[j]
            if j < 0:
                return False
        return True

    def to_dict(self) -> dict:
        """Plain-data form."""
        return {
            "type": "reading_losses",
            "name": self.name,
            "arrived": list(self.arrived),
            "lost": list(self.lost),
            "start": self.start,
        }
