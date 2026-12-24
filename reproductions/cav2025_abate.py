"""Branching bisimulation learning (Abate, Giacobbe, Micheletti and Schnitzer, CAV 2025,
arXiv:2504.12246).

- Figs. 4 and 5: the example program, its three classes, and the CTL* formula of Sec. 3.
- Tables 3, 4 and 5: the programs with several next states and their formulas. The tables
  print running times only, not the answers; the answers here are proven for all integer starting
  values. Every bisimulation is also proven with the paper's own conditions (5) to (7).
  For P6 Table 3 prints a formula about a and r, which P6 does not have; the authors' P6.ltl has
  the one about p < i used here. Table 5 prints three more such formulas for P5 to P7: left out.
- Table 2: the twelve programs with one next state; Table 1 (--full): the clocks. The answers must
  be those of the method of 2024 (reproductions/cav2024_abate.py).
- What the authors' files show about the tables (see docs/methods/abate2025branching.md).

Not reproduced: every time in the tables; the columns of nuXmv, Ultimate, CPAChecker and T2; one
formula of the programs P25 to P27 (no bisimulation found in the time limit).

Run:  python reproductions/cav2025_abate.py            (2 to 4 min)
      python reproductions/cav2025_abate.py --full     (also Table 1)
      python reproductions/cav2025_abate.py --times    (also ddma's own times)

The programs follow the authors' files (doi:10.5281/zenodo.15313537, CC BY 4.0, copyright of the
authors), ``C-Programs/nd-inf/*.c``, written again for ddma.
"""

import argparse
import operator
import re

import cav2024_abate as first_paper

from ddma.methods.branching_bisimulation import learn_branching_bisimulation
from ddma.methods.integer_program import IntegerProgram, both, either, ite

PATIENT = first_paper.PATIENT

_COMPARE = {
    ">=": operator.ge, "<=": operator.le, "==": operator.eq, "<": operator.lt, ">": operator.gt,
}  # fmt: skip
_ATOM = re.compile(r"(\w+) (>=|<=|==|!=|<|>) (-?\w+)")


def read(formulas, variables, labels=()):
    """The comparisons in the formulas (such as ``x >= 1`` or ``r < a``) as propositions, and the
    formulas with their names in quotes. ``labels``: propositions that have a name already."""
    labels = dict(labels)

    def side(word):
        if word in variables:
            k = variables.index(word)
            return lambda s: s[k]
        return lambda s: int(word)

    def name(m):
        a, op, b = m.groups()
        no, op = ("!", "==") if op == "!=" else ("", op)
        left, right, test = side(a), side(b), _COMPARE[op]
        labels[f"{a} {op} {b}"] = lambda s: test(left(s), right(s))
        return f'{no}"{a} {op} {b}"'

    return labels, [_ATOM.sub(name, f) for f in formulas]


def when(goes_on, *bodies):
    """Successor functions: one of ``bodies`` while ``goes_on`` holds, else the same state."""

    def step(body):
        return lambda s: tuple(ite(goes_on(s), new, old) for new, old in zip(body(s), s))

    return tuple(step(b) for b in bodies)


def stay(s):
    return s


def hand_out_guard(s):
    return both(s[2] > 0, s[0] >= s[2])


def moves_left(s):
    """Features for the trees of P25 to P27: c, r and the number of steps still to come."""
    return s[0], s[1], ite(hand_out_guard(s), s[2], 0)


def hand_out(at_most=None):
    """P25 to P28: as long as ``0 < cs <= c``, give out one of ``c`` or only count ``cs`` down."""

    def moves(s):
        return hand_out_guard(s) if at_most is None else both(hand_out_guard(s), s[0] <= at_most)

    return when(moves, lambda s: (s[0] - 1, s[1] + 1, s[2] - 1), lambda s: (*s[:2], s[2] - 1))


def robots(*moves):
    """Two robots, one coordinate each; one of them makes one of ``moves`` unless both are at 0."""

    def go(k, move):
        return lambda s: (move(s[0]), s[1]) if k == 0 else (s[0], move(s[1]))

    free = lambda s: either(s[0] < 0, s[0] > 0, s[1] < 0, s[1] > 0)  # noqa: E731
    return when(free, *(go(k, m) for k in (0, 1) for m in moves))


CLASH = {"clash": lambda s: both(s[0] == 0, s[1] == 0)}


def programs():
    """The programs of Tables 3 to 5 as (name, variables, successor functions, starting values,
    named propositions, groups of formulas, features of the trees). One bisimulation serves one
    group. ``!(...)`` of a listed formula is left out: its answer follows."""
    x, xy = ("x",), ("x", "y")
    arn, ipsu, wg = ("a", "r", "n"), ("i", "p", "s", "u"), ("w", "g")
    out = []

    def add(name, variables, steps, initial, named, linear, branching):
        out.append((name, variables, steps, initial, named, [linear + branching], None))

    # ---- loops that end or not
    add(
        "term-loop-nd", x,
        (
            lambda s: (ite(either(s[0] < -1, s[0] > 1), s[0] - 1, s[0]),),
            lambda s: (ite(s[0] < -1, s[0] - 1, ite(s[0] > 1, s[0] + 1, s[0])),),
        ),
        None, {"terminated": lambda s: both(s[0] >= -1, s[0] <= 1)},
        ["x < -1 -> G !terminated", "x > 1 -> F terminated", "F G x >= -1", "G F x >= -1"],
        ["G (x > 1 | x < -1)", "F (G x <= 1 | G x >= -1)", "G F x > 1", "EG (x > 1 | x < -1)",
         "AF (AG x <= 1 & AG x >= -1)", "A F (G F x <= 1 | G F x >= -1)"],
    )  # fmt: skip
    add(
        "term-loop-nd-2", x,
        when(lambda s: s[0] > 0, lambda s: (s[0] - 1,),
             lambda s: (ite(s[0] >= 3, s[0] + 1, s[0] - 1),)),
        None, {"terminated": lambda s: s[0] <= 0},
        ["x < 0 -> !F terminated", "x > 0 -> F terminated", "F G x > 0", "G F x > 0"],
        ["G F x == 0", "F (G x <= 1 | G x >= -1)", "EG AF x == 0", "AF (AG x <= 1 & AG x >= -1)",
         "A F (E G F x <= 1 & A G F x >= -1)"],
    )  # fmt: skip
    add(
        "term-loop-nd-y", xy,
        when(lambda s: s[0] > 0, lambda s: (s[0] - 1, s[1]),
             lambda s: (ite(s[0] >= s[1], s[0] + 1, s[0] - 1), s[1])),
        None, {"terminated": lambda s: s[0] <= 0},
        ["x > 0 -> F terminated", "x < y -> F terminated", "x < y -> G F terminated",
         "G F terminated"],
        ["EG AF x == 0", "G F x == 0", "E G (F x == 0 & F G x != 0)",
         "AF (AG x <= 1 & AG x >= -1)"],
    )  # fmt: skip
    end = {"terminated": lambda s: either(s[0] < 0, s[0] > 1000)}
    inside = lambda s: both(s[0] >= 0, s[0] <= 1000)  # noqa: E731
    three = ["x > 1 -> F terminated", "F terminated", "x > 1 -> F G terminated"]
    plus = lambda s: (s[0] + 1,)  # noqa: E731
    cube = lambda s: (4 * s[0] * s[0] * s[0] + 3 * s[0] * s[0] + 2 * s[0] + 1,)  # noqa: E731
    add("quadratic-nd", x, when(inside, plus, lambda s: (s[0] * s[0],)), None, end, three, [])
    add("cubic-nd", x, when(inside, plus, cube), None, end, three, [])
    add(
        "nlr-cond-nd", x, when(lambda s: s[0] * s[0] * s[0] <= 10000, plus, cube), None,
        {"terminated": lambda s: s[0] * s[0] * s[0] > 10000},
        ["G !terminated", "F terminated", "x > 1 -> F G terminated"], [],
    )  # fmt: skip

    # ---- P1 to P7
    down = lambda s: (1, ite(s[2] > 0, s[1], 1), ite(s[2] > 0, s[2] - 1, s[2]))  # noqa: E731
    for name, least, branching in [
        ("P1", 16, ["AG (a != 1 | AF r == 1)", "G (a != 1 | F r == 1)",
                    "E G F (a != 1 | F r == 1)"]),
        ("P2", 15, ["EF (a == 1 & EG r != 5)", "F (a == 1 & G r != 5)",
                    "E G F (a == 1 & E G r != 5)"]),
    ]:  # fmt: skip
        add(
            name, arn, (down, stay), lambda s, m=least: both(s[1] == 0, s[2] >= m), {},
            ["G n >= 0", "F a == 1", "G F n > 0", "r < a -> F G r < a"], branching,
        )  # fmt: skip
    add(
        "P3", arn, (lambda s: (ite(s[0] == 1, 0, 1), ite(s[1] == 1, 1, 0), s[2]), stay),
        lambda s: both(s[1] == 0, s[2] >= 15), {},
        ["G (a == 1 -> F r == 1)", "F a == 1", "G F n > 0", "r < a -> F G r < a"],
        ["AG (a != 1 | EF r == 1)", "G (a != 1 | F r == 1)", "E F G (a != 1 | A G r == 1)"],
    )  # fmt: skip
    add(
        "P4", arn,
        (lambda s: (1, ite(s[2] <= 1, 1, 0), s[2] - 1), lambda s: (1, ite(s[2] <= 0, 1, 0), s[2]),
         stay),
        lambda s: both(s[1] == 0, s[2] > 100), {},
        ["G (a == 1 -> F r == 1)", "F n == 1", "G F n > 0", "r < a -> F G r < a"],
        ["EF (a == 1 & AG r != 1)", "F (a == 1 & G r != 1)", "E G F (a == 1 & E G r != 1)"],
    )  # fmt: skip
    walk = lambda s: (ite(s[0] < s[1], s[0], s[0] + 1), s[1], 1, ite(s[0] < s[1], 1, s[3]))  # noqa: E731
    server = ["G (s == 1 -> F u == 1)", "F (s == 1 & u == 1)", "G F u == 1", "p < i -> F G u == 1"]
    add(
        "P5", ipsu, (walk, lambda s: (s[0], s[1], 1, 1)), None, {}, server,
        ["AG (s != 1 | AF u == 1)", "G (s != 1 | F u == 1)", "E F G (s != 1 | A F u == 1)"],
    )  # fmt: skip
    for name, branching in [
        ("P6", ["EF (s == 1 | EG u != 1)", "F (s == 1 | G u != 1)",
                "E G F (s == 1 & E F u != 1)"]),
        ("P7", ["AG (s != 1 | EF u == 1)", "G (s != 1 | F u == 1)",
                "E G (s != 1 | F u == 1 | E F u == 1)"]),
    ]:  # fmt: skip
        steps = (walk, lambda s: (s[0], s[1], 1, s[3]), stay)
        add(name, ipsu, steps, None, {}, server, branching)

    # ---- P17 to P28
    four = ["x <= 1 -> G x <= 1", "F x >= 1", "G F x >= 1", "F G x >= 1"]
    add(
        "P17", x, (plus, lambda s: (ite(s[0] <= 5, 1, s[0] + 1),)), None, {}, four,
        ["AG AF x >= 1", "G F x >= 1", "E G (F x >= 1 | A G E F x >= 1)"],
    )  # fmt: skip
    add(
        "P18", x, (plus, lambda s: (ite(s[0] > 2, 2, s[0] + 1),)), None, {}, [],
        ["EF EG x < 1", "F G x < 1", "E F F x >= 1 | A F E G x < 1"],
    )  # fmt: skip
    add(
        "P19", x, (plus, lambda s: (ite(both(s[0] <= 5, s[0] > 2), s[0] - 1, s[0] + 1),)), None,
        {}, four, ["AG EF x >= 1", "G F x >= 1", "E G (F x >= 1 | E F A G x >= 1)"],
    )  # fmt: skip
    add(
        "P20", x,
        (
            lambda s: (ite(s[0] < 0, s[0], s[0] + 1),),
            lambda s: (
                ite(s[0] < 0, s[0], ite(s[0] > 5, s[0] + 1, ite(s[0] > 2, s[0] - 1, s[0]))),
            ),
        ),
        lambda s: s[0] == 10, {},
        ["x <= 1 -> G x <= 1", "F x < 1", "G F x < 1", "F G x < 1"],
        ["EF AG x < 1", "F G x < 1", "E F G x >= 1 | A G F x >= 1"],
    )  # fmt: skip
    last = "E F G w >= 1 | A G F w >= 1"
    add("P21", wg, (lambda s: (1, ite(s[1] >= 1, 0, s[1])),), None, {},
        ["G F w != 1", "G F w == 5"], ["AG AF w == 1", "G F w == 1", last])  # fmt: skip
    add(
        "P22", wg, tuple((lambda s, v=v: (v, ite(s[1] >= 0, 0, s[1]))) for v in (0, 1)), None, {},
        [], ["EF EG w != 1", "F G w != 1", last],
    )  # fmt: skip
    add(
        "P23", wg,
        tuple(
            (lambda s, v=v: (ite(s[1] < 1, ite(s[0] >= 1, 0, s[0]), 1 if v else s[0]),
                             ite(s[1] < 1, s[1], 0)))
            for v in (True, False)
        ),
        None, {}, [], ["AG EF w == 1", "G F w == 1", last],
    )  # fmt: skip
    add(
        "P24", wg,
        (lambda s: (ite(s[0] > 0, 0, 1), 1), lambda s: (ite(s[0] > 0, 0, s[0]), 1), stay), None,
        {}, [], ["EF AG w != 1", "F G w != 1", last],
    )  # fmt: skip

    crs = ("c", "r", "cs")
    out.append(
        ("P25 to P27", crs, hand_out(), None, {},
         [["G c > 5"], ["F c < 5"], ["G F r >= 5"], ["F G c > 5"],
          ["c > 5 -> AF r > 5", "c > 5 -> F r > 5", "c > 5 & EG r <= 5", "c > 5 & G r <= 5",
           "c <= 5 | EF r > 5", "c <= 5 | F r > 5"]],
         moves_left)
    )  # fmt: skip
    add("P28", crs, hand_out(at_most=5), None, {}, [],
        ["c > 5 & AG r <= 5", "c > 5 & G r <= 5",
         "E G (F c == 5 | (G c > 5 & F G r > 5))"])  # fmt: skip

    # ---- two robots on two crossing lines
    for name, steps in [
        ("two-robots", robots(lambda v: v + 1)),
        ("two-robots-actions", robots(lambda v: v + 1, lambda v: v + 2, lambda v: v + 4)),
        (
            "two-robots-quadratic",
            robots(
                lambda v: v + 1,
                lambda v: ite(v <= 0, v + 1, 2 * v),
                lambda v: ite(v <= 0, v + 1, v * v),
            ),
        ),
    ]:
        add(name, ("x_1", "y_2"), steps, None, CLASH,
            ["x_1 >= 1 -> G !clash", "y_2 >= 1 -> G !clash", "F (G clash | G !clash)"],
            [])  # fmt: skip
    return out


def learn(name, variables, steps, initial, named, formulas, features=None):
    """The proven bisimulation for the propositions of ``formulas``, and the formulas to ask."""
    labels, asked = read(formulas, variables, named)
    program = IntegerProgram(variables, steps, labels, initial=initial, name=name)
    b = learn_branching_bisimulation(program, features=features, **PATIENT)
    b.verify()
    return b, asked


def answer(b, formula):
    """ "yes": from every start; "no": from none; "some": it depends on the start."""
    classes = b.check(formula).classes
    seen = {ok for ok, first in zip(classes, b.initial_members) if first is not None}
    return "some" if len(seen) > 1 else "yes" if True in seen else "no"


def figure_4():
    print("Figs. 4 and 5: the example")
    test = lambda s: both(s[0] > 0, 2 * s[0] <= s[1])  # noqa: E731
    steps = (
        lambda s: (ite(test(s), s[0] - s[1], s[0]),
                   ite(both(s[0] > 0, 2 * s[0] > s[1]), s[1] - s[0], s[1])),
        lambda s: (s[0], ite(s[0] > 0, s[1] - s[0], s[1])),
    )  # fmt: skip
    formula = "E F G x <= 0 & E G x > 0"
    b, (asked,) = learn("figure 4", ("x", "y"), steps, None, {}, [formula])
    b.check_pairs()
    places = {"a": lambda s: s[0] <= 0, "b": test, "c": lambda s: both(s[0] > 0, 2 * s[0] > s[1])}
    name = {}
    for c in range(b.n_classes):
        name[c] = next(k for k, where in places.items() if same_set(b, c, where))
    edges = sorted(name[c] + name[d] for c, ds in enumerate(b.successor) for d in ds)
    print("  classes a: x <= 0, b: x > 0 and 2x <= y, c: x > 0 and 2x > y; steps", *edges)
    good = [name[c] for c, ok in enumerate(b.check(asked).classes) if ok]
    print(f"  {formula}: true exactly in class", *good, end="\n\n")


def same_set(b, c, where):
    """True when class ``c`` is the set given by ``where``."""
    return first_paper.same_set(b.program, b.region([c]), where)


def tables_3_to_5(times=False, only=None):
    print("Tables 3 to 5: yes = from every start, no = from none, some = depends on the start")
    for name, variables, steps, initial, named, groups, features in programs():
        if only and name not in only:
            continue
        print(f"  {name}")
        for formulas in groups:
            b, asked = learn(name, variables, steps, initial, named, formulas, features)
            b.check_pairs()
            for f, g in zip(formulas, asked):
                print(f"    {answer(b, g):4s}  {f}")
            if times:
                print(f"          [{b.n_classes} classes, {b.seconds:.2f} s]")
    print()


def table_2(times=False):
    print("Table 2: programs with one next state")
    solved = 0
    for program, *_ in first_paper.programs():
        b = learn_branching_bisimulation(program, **PATIENT)
        b.verify()
        good = [c for c, ok in enumerate(b.check("F done").classes) if ok]
        text, ends = first_paper.ENDS[program.name]
        right = first_paper.same_set(program, b.region(good), ends)
        solved += right
        extra = f"  [{b.n_classes} classes, {b.seconds:.2f} s]" if times else ""
        print(f"  {program.name:12s} ends exactly when {text}: {right}{extra}")
    print(f"  solved: {solved} of 12 (the paper: 12 of 12)\n")


def table_1(times=False):
    print("Table 1: clocks, one bisimulation for both questions")
    for r in (10, 100, 1000, 2000, 5000, 10000):
        for safe in (True, False):
            b = learn_branching_bisimulation(first_paper.clocks(r, safe), **PATIENT)
            b.verify()
            extra = f"  [{b.n_classes} classes, {b.seconds:.2f} s]" if times else ""
            print(
                f"  {'sf' if safe else 'usf':3s} r = {r:5d}: G(safe) {b.check('G safe').holds}, "
                f"GF(sync) {b.check('G F sync').holds}{extra}"
            )
    print()


def authors_files():
    print("What the authors' files show")

    # P25 to P28: the Python file sets the new c and r back to the old ones
    crs, formulas = ("c", "r", "cs"), ["c > 5 & G r <= 5"]
    changed = (*when(hand_out_guard, lambda s: (s[0], s[1], s[2] - 1)), stay)
    start = lambda s: both(s[0] == 6, s[1] == 0, s[2] == 6)  # noqa: E731
    print("  P26 from c = 6, r = 0, cs = 6, does c > 5 and always r <= 5 hold?")
    for text, steps in (("C file", hand_out()), ("Python file", changed)):
        b, (g,) = learn("P26", crs, steps, start, {}, formulas, moves_left)
        print(f"    {text}: {answer(b, g)}")

    # P3 and P18: other successor functions
    other = {
        "P3": lambda s: (ite(s[0] == 1, 0, 1), ite(s[1] == 1, 0, 1), s[2]),
        "P18": lambda s: (ite(s[0] > 2, 2, s[0]),),
    }
    for (name, variables, steps, initial, named, *_), formula in zip(
        [p for p in programs() if p[0] in other], ["AG (a != 1 | EF r == 1)", "EF EG x < 1"]
    ):
        print(f"  {name}: {formula}")
        kept = tuple(s for s in steps if s is stay or name == "P18")[:1]
        for text, use in (("C file", steps), ("Python file", (*kept, other[name]))):
            b, (g,) = learn(name, variables, use, initial, named, [formula])
            print(f"    {text}: {answer(b, g)}")

    # P17: the tree of the Python file asks only for x <= 5
    x = ("x",)
    p17 = (lambda s: (s[0] + 1,), lambda s: (ite(s[0] <= 5, 1, s[0] + 1),))
    b, _ = learn("P17", x, p17, None, {}, ["x <= 5"])
    same = b.class_of((0,)) == b.class_of((2,))
    print(f"  P17: a bisimulation for x <= 5 has {b.n_classes} classes; 0 and 2 share one: {same},")
    b, (g,) = learn("P17", x, p17, None, {}, ["x <= 1 -> G x <= 1"])
    v = b.check(g).classes
    print(
        "    but x <= 1 -> G x <= 1 holds at 0 and at 2:", v[b.class_of((0,))], v[b.class_of((2,))]
    )

    # two-robots-actions in C: a negative number has a negative remainder, so a robot can go back
    def moved(state, n):
        rest = abs(n) % 3 if n >= 0 else -(abs(n) % 3)
        x, y = state
        return (x + 1 + rest, y) if n % 2 == 0 else (x, y + 1 + rest)

    run = [(2, 0)]
    for n in (-2, -2):
        run.append(moved(run[-1], n))
    print("  two-robots-actions.c, the random number -2 twice:", " -> ".join(map(str, run)))
    print("    so x_1 >= 1 -> G !clash is false for the C file")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    args.add_argument("--times", action="store_true", help="print ddma's times and class counts")
    args.add_argument("--full", action="store_true", help="also Table 1")
    args = args.parse_args()
    figure_4()
    tables_3_to_5(args.times)
    table_2(args.times)
    if args.full:
        table_1(args.times)
    authors_files()
