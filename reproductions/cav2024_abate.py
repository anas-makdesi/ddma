"""Bisimulation learning (Abate, Giacobbe and Schnitzer, CAV 2024, arXiv:2405.15723).

- Table 2: the twelve programs (Euclid's algorithm by repeated subtraction is Fig. 1). For each
  one a proven split of all starting values into those that end and those that do not, and the
  answers to "does every run end?" for the two versions of the table ("term": starting values
  that end; "not term": all of them).
- Table 1: the two clock synchronization protocols, G(safe) and GF(sync), for six values of the
  time discretization r (three without --full). The bisimulation keeps both propositions.
- What the authors' files show about the two tables (see docs/methods/abate2024bisimulation.md).
- Fig. 9: a program without any finite bisimulation; the search must give up.

Not reproduced: every time in the tables and the columns of nuXmv, CPAChecker and Ultimate.

Run:  python reproductions/cav2024_abate.py            (about 40 s)
      python reproductions/cav2024_abate.py --full     (all six values of r, about 1 min)
      python reproductions/cav2024_abate.py --times    (also ddma's own times)

The programs follow the authors' artifact (doi:10.5281/zenodo.11109292, MIT licence, copyright
2024 Yannik Schnitzer), files ``src/conditional_termination_succ_trees.py`` and
``src/clock_synchronization_succ_trees.py``, written again for ddma.
"""

import argparse

import z3

from ddma.methods.bisimulation_learning import LearningFailed, learn_bisimulation
from ddma.methods.integer_program import IntegerProgram, both, either, ite, negate

#: Limits in seconds, far above the times needed: the answers must not depend on the machine.
PATIENT = {"time_limit": 1800, "query_timeout": 600}


# ---------------------------------------------------------------------------- the programs
def loop(name, variables, goes_on, body, domain=None):
    """``while (goes_on) body`` as a program with the proposition ``done``; a finished run
    repeats its last state."""

    def step(x):
        c = goes_on(x)
        return tuple(ite(c, new, old) for new, old in zip(body(x), x))

    return IntegerProgram(
        variables, step, {"done": lambda x: negate(goes_on(x))}, domain=domain, name=name
    )


def programs():
    """Table 2: program, starting values of the "term" version, whether the table has a "not
    term" version. The last two are read from the authors' C files (``C-Programs/*-term.c``)."""
    x, xy, xyz = ("x",), ("x", "y"), ("x", "y", "z")
    big = 1073741824
    return [
        (
            loop("term-loop-1", x, lambda s: s[0] != 0, lambda s: (s[0] - 1,)),
            lambda s: s[0] >= 0,
            True,
        ),
        (
            loop("term-loop-2", xy, lambda s: s[0] > 0, lambda s: (s[0] + s[1], s[1])),
            lambda s: s[1] < 0,
            True,
        ),
        (
            loop("audio-compr", x, lambda s: s[0] < big, lambda s: (2 * s[0],)),
            lambda s: s[0] > 0,
            True,
        ),
        (
            loop(
                "euclid",
                xy,
                lambda s: s[0] != s[1],
                lambda s: (
                    ite(s[0] > s[1], s[0] - s[1], s[0]),
                    ite(s[0] > s[1], s[1], s[1] - s[0]),
                ),
            ),
            lambda s: both(s[0] > 0, s[1] > 0),
            True,
        ),
        (
            loop(
                "greater",
                xy,
                lambda s: s[0] >= 0,
                lambda s: (ite(s[0] <= s[1], s[0] - 1, s[0]), s[1]),
            ),
            lambda s: s[0] <= s[1],
            True,
        ),
        (
            loop(
                "smaller",
                xy,
                lambda s: s[0] >= 0,
                lambda s: (ite(s[1] <= -s[0], s[0] - 1, s[0]), s[1]),
            ),
            lambda s: s[1] <= -s[0],
            True,
        ),
        (
            loop(
                "conic",
                xy,
                lambda s: s[0] >= 0,
                lambda s: (ite(either(s[1] <= -s[0], s[0] <= s[1]), s[0] - 1, s[0]), s[1]),
            ),
            lambda s: either(s[0] <= s[1], s[1] <= -s[0]),
            True,
        ),
        (
            loop(
                "disjunction",
                xyz,
                lambda s: either(s[0] < s[1], s[0] < s[2]),
                lambda s: (s[0] + 1, s[1], s[2]),
            ),
            None,
            False,
        ),
        (
            loop(
                "parallel",
                xy,
                lambda s: either(s[0] > 0, s[1] > 0),
                lambda s: (ite(s[0] > 0, s[0] - 1, s[0]), ite(s[0] > 0, s[1], s[1] - 1)),
            ),
            None,
            False,
        ),
        (
            loop("quadratic", x, lambda s: s[0] < 1000, lambda s: (s[0] * s[0],)),
            lambda s: s[0] > 1,
            False,
        ),
        (
            loop("cubic", x, lambda s: s[0] < 10000, lambda s: (s[0] * s[0] * s[0],)),
            lambda s: s[0] > 1,
            True,
        ),
        (
            loop(
                "nlr-cond",
                x,
                lambda s: s[0] * s[0] * s[0] * s[0] * s[0] <= 100,
                lambda s: (s[0] * s[0] * s[0],),
            ),
            lambda s: s[0] > 1,
            True,
        ),
    ]


def valid(r):
    """The clock values with which the protocols still move (authors' ``valid_clocks``)."""
    return lambda s: both(s[1] - s[0] <= r, s[0] <= r, 2 * s[1] <= 5 * r)


def clock_step(r, safe, protocol="tte"):
    """One step of the two clocks (rates 1 and 2). The safe variants set both to 0 when the
    first one reaches ``r``; the interactive convergence algorithm ("con") only if the clocks
    differ by at most the threshold, in the form of the authors' Python file."""

    def step(s):
        reset = s[0] == r
        if protocol == "con":
            reset = both(reset, s[0] - s[1] <= r)
        new = (s[0] + 1, s[1] + 2)
        if safe:
            new = tuple(ite(reset, 0, v) for v in new)
        return tuple(ite(valid(r)(s), v, old) for v, old in zip(new, s))

    return step


def clocks(r, safe, protocol="tte"):
    """Table 1. Starting values: y = 0 and 0 <= x <= 0.8 r (safe variants, as in most of the
    authors' files ``nuXmv-files/synch_tte/tte_sf_*.smv``) or 0 <= x <= r/10 (without the reset, a
    part of the authors' starting values, so an answer "no" carries over to all of them).
    ``safe``: the clocks differ by at most r, as the authors test it (y - x <= r)."""

    def domain(s):
        out = both(s[0] >= 0, s[1] >= 0)
        # without the reset 2x - y never changes, so this smaller set keeps every run inside;
        # on all x, y >= 0 the answers are the same and the search takes longer
        return out if safe else both(out, s[1] <= 2 * s[0], 5 * (2 * s[0] - s[1]) <= r)

    return IntegerProgram(
        ("x", "y"),
        clock_step(r, safe, protocol),
        {"safe": lambda s: s[1] - s[0] <= r, "sync": lambda s: s[0] == s[1]},
        domain=domain,
        initial=lambda s: both((5 if safe else 40) * s[0] <= 4 * r, s[1] == 0),
        name=f"{protocol}-{'sf' if safe else 'usf'}-{r}",
    )


# ------------------------------------------------------------------------------- questions
def prove(claim, *given):
    """True when ``claim`` follows from ``given`` for all integers, else a counterexample."""
    s = z3.Solver()
    s.add(*given, z3.Not(claim))
    r = s.check()
    if r == z3.unsat:
        return True
    if r == z3.sat:
        return s.model()
    raise RuntimeError("Z3 cannot decide")


def same_set(program, a, b):
    """True when the predicates ``a`` (Z3 term) and ``b`` (function) agree on the state set."""
    t = program.terms()
    return prove(a == b(t["x"]), t["domain"]) is True


# starting values from which each program ends, worked out by hand and compared with the
# learned classes for all integers
ENDS = {
    "term-loop-1": ("x >= 0", lambda s: s[0] >= 0),
    "term-loop-2": ("x <= 0 or y < 0", lambda s: either(s[0] <= 0, s[1] < 0)),
    "audio-compr": ("x > 0", lambda s: s[0] > 0),
    "euclid": (
        "x = y or (x > 0 and y > 0)",
        lambda s: either(s[0] == s[1], both(s[0] > 0, s[1] > 0)),
    ),
    "greater": ("x < 0 or x <= y", lambda s: either(s[0] < 0, s[0] <= s[1])),
    "smaller": ("x < 0 or y <= -x", lambda s: either(s[0] < 0, s[1] <= -s[0])),
    "conic": (
        "x < 0 or x <= y or y <= -x",
        lambda s: either(s[0] < 0, s[0] <= s[1], s[1] <= -s[0]),
    ),
    "disjunction": ("always", lambda s: either(s[0] >= 0, s[0] < 0)),
    "parallel": ("always", lambda s: either(s[0] >= 0, s[0] < 0)),
    "quadratic": ("x <= -2 or x >= 2", lambda s: either(s[0] <= -2, s[0] >= 2)),
    "cubic": ("x >= 2", lambda s: s[0] >= 2),
    "nlr-cond": ("x >= 2", lambda s: s[0] >= 2),
}


def table_2(times=False):
    print("Table 2: programs. Proven for all integer starting values:")
    solved = 0
    for program, term, has_other in programs():
        b = learn_bisimulation(program, **PATIENT)
        b.verify()
        verdict = b.check("F done")
        text, ends = ENDS[program.name]
        good = [c for c, ok in enumerate(verdict.classes) if ok]
        right = same_set(program, b.region(good), ends)
        t = program.terms()["x"]
        inside = verdict.holds if term is None else prove(b.region(good), term(t)) is True
        solved += right and inside
        extra = f"  [{b.n_classes} classes, {b.seconds:.2f} s]" if times else ""
        print(f"  {program.name:12s} ends exactly when {text}: {right}{extra}")
        print(f'  {"":12s} "term" version ends from every start: {inside}', end="")
        print(f"; every start ends: {verdict.holds}" + ("" if has_other else " (not in the table)"))
    print(f"  solved: {solved} of 12 (the paper: 12 of 12)\n")


def table_1(times=False, full=False):
    print("Table 1: clocks, start y = 0 and x up to 0.8 r (sf) or r/10 (usf). One bisimulation")
    print("for both questions:")
    for r in (10, 100, 1000, 2000, 5000, 10000) if full else (10, 1000, 10000):
        t = clocks(r, True).terms()["x"]
        here = both(t[0] >= 0, t[1] >= 0)
        same = []
        for safe in (True, False):
            one, two = clock_step(r, safe)(t), clock_step(r, safe, "con")(t)
            same.append(prove(both(*(a == b for a, b in zip(one, two))), here) is True)
            b = learn_bisimulation(clocks(r, safe), **PATIENT)
            b.verify()
            extra = f"  [{b.n_classes} classes, {b.seconds:.2f} s]" if times else ""
            print(
                f"  {'sf' if safe else 'usf':3s} r = {r:5d}: G(safe) {b.check('G safe').holds}, "
                f"GF(sync) {b.check('G F sync').holds}{extra}"
            )
        print(f"      r = {r:5d}: tte and con are the same function for x, y >= 0: {same}")
    print()


def python_versions():
    """The four loops that the authors' Python file writes differently from their C files, with
    the starting values from which they end."""
    x = ("x",)
    big = 1073741824
    return [
        (
            loop("audio-compr", x, lambda s: both(s[0] >= 0, s[0] < big), lambda s: (2 * s[0],)),
            ("x != 0", lambda s: either(s[0] < 0, s[0] > 0)),
        ),
        (
            loop(
                "quadratic",
                x,
                lambda s: s[0] <= 1000,
                lambda s: (ite(s[0] >= 0, s[0] * s[0], s[0]),),
            ),
            ("x >= 2", lambda s: s[0] >= 2),
        ),
        (
            loop("cubic", x, lambda s: s[0] <= 10000, lambda s: (4 * s[0] * s[0] * s[0],)),
            ("x >= 1", lambda s: s[0] >= 1),
        ),
        (
            loop(
                "nlr-cond",
                x,
                lambda s: s[0] * s[0] * s[0] <= 100,
                lambda s: (ite(s[0] * s[0] + s[0] <= 100, s[0] * s[0] * s[0], s[0]),),
            ),
            ("x >= 2", lambda s: s[0] >= 2),
        ),
    ]


def authors_files():
    print("What the authors' files show")
    print("  four programs are written differently in the Python file; there they end exactly when")
    for program, (text, ends) in python_versions():
        b = learn_bisimulation(program, **PATIENT)
        b.verify()
        good = [c for c, ok in enumerate(b.check("F done").classes) if ok]
        print(f"    {program.name:12s} {text}: {same_set(program, b.region(good), ends)}")
    states = [(r, r * 5 * r // 2) for r in (10, 100, 1000, 10000)]
    print("  states r * 2.5 r:", ", ".join(f"r = {r}: {n:g}" for r, n in states))
    print("  (Table 1 prints 2500 for r = 100)")

    # without the reset a clock pair stops moving once x > r: it is unsafe only from 2x <= y
    p = clocks(1000, False)
    q = IntegerProgram(
        p.variables,
        p.steps,
        {"safe": p.labels["safe"]},
        domain=lambda s: both(s[0] >= 0, s[1] >= 0),
        initial=lambda s: both(s[0] >= 100, s[0] <= 900, s[1] <= 100),
        name="usf-1000",
    )
    b = learn_bisimulation(q, **PATIENT)
    b.verify()
    v = b.check("G safe")
    bad = b.region([c for c, ok in enumerate(v.classes) if not ok])
    split = same_set(q, bad, lambda s: either(s[1] >= 2 * s[0], s[1] - s[0] > 1000))
    print("  'unsafe' variant, r = 1000, any x, y >= 0:")
    print(f"    leaves the safe set exactly from y >= 2x or y - x > r: {split}")
    print(f"    from the start values of con.smv (x >= 100, y <= 100) it stays safe: {v.holds}")

    # con.smv, r = 1000: resets at x = 500 and 1000, only when the clocks differ by <= 500
    x, y = 760, 0
    while not (x in (500, 1000) and abs(x - y) <= 500) and x < 1000:
        x, y = x + 1, y + 2
    print(f"  con.smv from (760, 0): at x = {x} the clocks differ by {abs(x - y)} > 500, no reset,")
    print("    and the next value 1001 is outside the declared range 0..1000 (no successor)")

    # the ranking condition without a lower bound accepts a false answer on the integers
    n = z3.Int("n")
    step = z3.If(n <= 0, n - 1, n)
    accepted = prove(z3.Or(step >= 1, z3.And(step <= 0, n > step)), n <= 0) is True
    print("  x := x - 1 while x <= 0, goal x >= 1, ranking function x:")
    print(f"    conditions as coded by the authors (no lower bound) hold: {accepted}")
    p = IntegerProgram(
        ("x",), lambda s: (ite(s[0] <= 0, s[0] - 1, s[0]),), {"goal": lambda s: s[0] >= 1}
    )
    print(f"    ddma: every run reaches the goal: {learn_bisimulation(p).check('F goal').holds}\n")


def figure_9():
    # the number n = 2 k + odd counts down to zero
    program = IntegerProgram(
        ("k", "odd"),
        lambda s: (
            ite(both(s[1] == 0, s[0] > 0), s[0] - 1, s[0]),
            ite(s[0] + s[1] > 0, 1 - s[1], 0),
        ),
        {"zero": lambda s: both(s[0] == 0, s[1] == 0), "odd": lambda s: s[1] == 1},
        domain=lambda s: both(s[0] >= 0, s[1] >= 0, s[1] <= 1),
        name="even_odd",
    )
    sizes = ((0, 1), (1, 2), (2, 3))
    try:
        learn_bisimulation(program, time_limit=60, sizes=sizes)
        print("Fig. 9: a bisimulation was found (wrong)")
    except LearningFailed:
        print("Fig. 9: even and odd count down: no bisimulation found with up to 3 classes per")
        print("observation (the paper shows that there is no finite one)")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--times", action="store_true", help="print ddma's times and class counts")
    args.add_argument("--full", action="store_true", help="all six values of r in Table 1")
    args = args.parse_args()
    table_2(args.times)
    table_1(args.times, args.full)
    authors_files()
    figure_9()
