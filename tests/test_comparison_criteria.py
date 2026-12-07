"""Comparison criteria: open family/criterion registries and Pareto dominance (D1-D4 of
the criteria decision doc)."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest

from ddma import comparison as cmp
from ddma.comparison import _core

G = cmp.GuaranteeSummary("model_containment")
SOUND = {"soundness_rate": 1.0, "soundness_rate_vertices": 1.0}


def run(method, seed=0, status="ok", access="data", benchmark="b", pointwise=None, **metrics):
    """A synthetic ok run of the model task (sound unless the metrics say otherwise). A
    given ``mu`` is also its per-point value at 10 test points (so ``mu_common`` = ``mu``)
    unless ``pointwise`` is given."""
    if pointwise is None:
        mu = metrics.get("mu")
        pointwise = {} if mu is None else {"mu": np.full(10, float(mu))}
    return cmp.Run(
        method=method,
        benchmark=benchmark,
        task="model",
        status=status,
        metrics={**SOUND, "bounded_fraction": 1.0, **metrics},
        guarantee=G,
        budget=cmp.Budget(seed=seed),
        access=access,
        pointwise=pointwise,
    )


def dom(runs, **kw):
    return cmp.dominance(runs, "model", "b", **kw)


def test_builtin_families_and_tags():
    fams = cmp.families()
    assert {"soundness", "guarantee", "coverage", "tightness", "outcome", "cost"} <= set(fams)
    assert fams["soundness"].gate and not fams["tightness"].gate
    ms = cmp.metrics()
    assert ms["mu"].family == "tightness" and ms["mu"].kind == "semantic"
    assert ms["runtime_s"].kind == "cost"
    # soundness metrics are gates, never ranked; unordered sizes are not ranked
    crit = cmp.criteria()
    for name in ("soundness_rate", "invariance_violation_rate_boundary", "representation_size"):
        assert name in ms and name not in crit
    assert {"mu_common", "bounded_fraction", "safe_set_fraction", "runtime_s"} <= set(crit)
    # mu on the own region is shown, not ranked (D2)
    assert "mu" not in crit and ms["mu"].scored and not ms["mu"].use_in_dominance
    for m in ms.values():
        assert m.family in fams, m.name
        assert m.kind in cmp.CRITERION_KINDS


def test_metric_compare():
    lo = cmp.Metric("x", "", better="lower")
    hi = cmp.Metric("y", "", better="higher")
    assert lo.compare(1, 2) == 1 and lo.compare(2, 1) == -1 and lo.compare(1, 1) == 0
    assert hi.compare(1, 2) == -1
    assert hi.compare(math.inf, 20) == 1 and hi.compare(math.inf, math.inf) == 0
    assert lo.compare(math.nan, 1) is None
    t = cmp.Metric("t", "", better="lower", rtol=0.2, atol=0.01)
    assert t.compare(1.0, 1.1) == 0 and t.compare(1.0, 1.5) == 1
    assert t.compare(0.001, 0.009) == 0
    assert cmp.Metric("n", "").compare(1, 2) is None
    with pytest.raises(ValueError):
        cmp.Metric("bad", "", better="up")
    with pytest.raises(ValueError):
        cmp.Metric("bad", "", kind="pretty")


def test_dominance_basic_front_and_antisymmetry():
    runs = [
        run("tight", mu=2.0, runtime_s=1.0),
        run("loose", mu=4.0, runtime_s=1.0),
        run("fast", mu=3.0, runtime_s=0.1),
    ]
    d = dom(runs, criteria=["mu", "runtime_s"])
    assert d.verdict("tight", "loose") == "dominates"
    assert d.verdict("loose", "tight") == "dominated"
    assert d.verdict("tight", "fast") == "incomparable"
    assert d.verdict("fast", "loose") == "dominates"
    assert set(d.front) == {"tight", "fast"}
    assert d.dominated_by("loose") == ("tight", "fast")
    p = d.pairs[("tight", "fast")]
    assert p.better == ("mu",) and p.worse == ("runtime_s",)


def test_equal_and_tolerance():
    runs = [run("a", mu=2.0, runtime_s=1.0), run("b", mu=2.0, runtime_s=1.05)]
    d = dom(runs, criteria=["mu", "runtime_s"])
    assert d.verdict("a", "b") == "equal" and set(d.front) == {"a", "b"}


def test_soundness_gate_excludes_refuted_vacuous_and_failed_runs():
    runs = [
        run("good", mu=3.0),
        run("cheat", mu=1.0, soundness_rate=0.9),  # refuted: tighter but unsound
        run("empty", mu=None, bounded_fraction=0.0),  # vacuous
        cmp.Run("broken", "b", "model", "error", message="boom"),
        cmp.Run("elsewhere", "b", "model", "not_applicable", message="no"),
    ]
    d = dom(runs)
    assert d.methods == ("good",) and d.front == ("good",)
    assert "refuted" in d.excluded["cheat"] and "vacuous" in d.excluded["empty"]
    assert "ok in 0/1" in d.excluded["broken"]
    assert "elsewhere" not in d.excluded  # never applied: not part of the comparison


def test_missing_criterion_is_not_a_loss():
    runs = [run("a", mu=2.0, runtime_s=1.0), run("b", runtime_s=1.0)]
    d = dom(runs, criteria=["mu", "runtime_s"])
    p = d.pairs[("a", "b")]
    assert p.missing == ("mu",) and p.verdict == "equal"
    runs = [run("a", mu=2.0, bounded_fraction=None), run("b", runtime_s=1.0, bounded_fraction=None)]
    assert dom(runs, criteria=["mu", "runtime_s"]).verdict("a", "b") == "not comparable"


def test_seed_rule():
    # A's worst seed (2.5) beats B's median (3.0): better
    a = [run("A", s, mu=v) for s, v in enumerate((2.0, 2.2, 2.5))]
    b = [run("B", s, mu=v) for s, v in enumerate((2.4, 3.0, 3.5))]
    assert dom(a + b, criteria=["mu"]).verdict("A", "B") == "dominates"
    # overlapping spreads: a tie
    b = [run("B", s, mu=v) for s, v in enumerate((2.1, 2.3, 2.6))]
    assert dom(a + b, criteria=["mu"]).verdict("A", "B") == "equal"
    # refuted in one seed: not ranked
    b = [run("B", 0, mu=3.0), run("B", 1, mu=3.0, soundness_rate=0.5), run("B", 2, mu=3.0)]
    d = dom(a + b, criteria=["mu"])
    assert "B" in d.excluded and "1/3" in d.excluded["B"]
    # an error in one seed: not ranked
    b = [run("B", 0, mu=3.0), run("B", 1, status="error"), run("B", 2, mu=3.0)]
    assert dom(a + b, criteria=["mu"]).excluded["B"] == "ok in 2/3 runs"


def test_open_registry_custom_family_and_partial_order():
    """A new family and a criterion with partially ordered values (here a pair
    (epsilon, confidence): better only if better or equal in both) join the ranking."""

    def pair_order(a, b):
        if a == b:
            return 0
        if a[0] <= b[0] and a[1] >= b[1]:
            return 1
        if a[0] >= b[0] and a[1] <= b[1]:
            return -1
        return None

    fam = cmp.register_family(cmp.Family("test_strength", "test family"))
    crit = cmp.register_criterion(
        cmp.Criterion(
            "test_eps_conf", "test", family="test_strength", kind="semantic", order=pair_order
        )
    )
    try:
        assert "test_eps_conf" in cmp.criteria()
        runs = [
            run("a", test_eps_conf=(0.1, 0.99)),
            run("b", test_eps_conf=(0.2, 0.95)),
            run("c", test_eps_conf=(0.05, 0.9)),
        ]
        d = dom(runs, criteria=["test_eps_conf"])
        assert d.verdict("a", "b") == "dominates"
        assert d.verdict("a", "c") == "incomparable"
        assert set(d.front) == {"a", "c"}
        # several seeds: better only if every seed of a beats every seed of b
        runs2 = runs + [run("a", 1, test_eps_conf=(0.3, 0.9))]
        runs2 += [run("b", 1, test_eps_conf=(0.2, 0.95)), run("c", 1, test_eps_conf=(0.05, 0.9))]
        assert dom(runs2, criteria=["test_eps_conf"]).verdict("a", "b") == "incomparable"
        with pytest.raises(ValueError, match="unknown family"):
            cmp.register_metric(cmp.Metric("test_orphan", "", family="nope"))
        with pytest.raises(ValueError, match="not criteria"):
            dom(runs, criteria=["soundness_rate"])
    finally:
        _core._METRICS.pop(crit.name)
        _core._FAMILIES.pop(fam.name)


def test_groups_tracks_guarantee_kinds_and_subsets():
    runs = [
        run("data_a", mu=3.0),
        run("data_b", mu=4.0),
        run("model_m", mu=1.5, access="model"),
    ]
    res = cmp.Results(tuple(runs))
    ds = res.dominances(criteria=["mu"], group_by=("track",))
    assert {d.group for d in ds} == {"data track", "model track"}
    data = next(d for d in ds if d.group == "data track")
    assert data.front == ("data_a",) and "model_m" not in data.methods
    assert "(model, data track)" in data.to_markdown()
    # default grouping: track and guarantee kind
    assert {d.group for d in res.dominances(criteria=["mu"])} == {
        "data track, deterministic guarantee",
        "model track, deterministic guarantee",
    }
    with pytest.raises(ValueError, match="several groups"):
        res.dominance("model", "b")
    together = res.dominances(group_by=(), criteria=["mu"])
    assert len(together) == 1 and together[0].front == ("model_m",)
    sub = res.dominance("model", "b", criteria=["mu"], include=lambda r: r.method != "data_a")
    assert sub.methods == ("data_b", "model_m")
    # probabilistic and deterministic guarantees ranked apart
    pac = cmp.GuaranteeSummary("model_containment", confidence=0.99)
    runs2 = runs[:2] + [replace(run("pac", mu=1.0), guarantee=pac)]
    ds = cmp.Results(tuple(runs2)).dominances(group_by=("track", "guarantee"), criteria=["mu"])
    assert {d.group for d in ds} == {
        "data track, deterministic guarantee",
        "data track, probabilistic guarantee",
    }
    # a custom grouping
    cmp.register_grouping("test_initial", lambda r: r.method[0])
    try:
        ds = res.dominances(group_by=("test_initial",), criteria=["mu"])
        assert {d.group for d in ds} == {"d", "m"}
    finally:
        cmp.GROUPINGS.pop("test_initial")
    with pytest.raises(ValueError, match="unknown grouping"):
        res.dominances(group_by=("nope",))
    # one group only: not split, no label (default grouping)
    one = cmp.Results(tuple(runs[:2])).dominances(criteria=["mu"], group_by=("track",))
    assert len(one) == 1 and one[0].group == "all"


def test_change_and_retire_a_criterion():
    runs = [run("a", mu=2.0, runtime_s=5.0), run("b", mu=3.0, runtime_s=0.1)]
    old = cmp.retire_criterion("runtime_s")
    try:
        assert "runtime_s" not in cmp.criteria() and "runtime_s" in cmp.metrics()
        assert dom(runs).verdict("a", "b") == "dominates"
        with pytest.raises(ValueError, match="registered differently"):
            cmp.register_metric(old)
        cmp.register_metric(replace(old, rtol=100.0), replace_existing=True)
        assert dom(runs).verdict("a", "b") == "dominates"  # times now tie
    finally:
        cmp.register_metric(old, replace_existing=True)
    assert dom(runs).verdict("a", "b") == "incomparable"


def test_kinds_filter():
    runs = [run("a", mu=2.0, runtime_s=5.0), run("b", mu=3.0, runtime_s=0.1)]
    assert dom(runs).verdict("a", "b") == "incomparable"
    assert dom(runs, kinds=["semantic"]).verdict("a", "b") == "dominates"


def test_markdown_json_and_counts():
    runs = [
        run("a", mu=2.0),
        run("b", mu=3.0),
        run("c", mu=1.0, soundness_rate=0.5),
        run("a", benchmark="b2", mu=5.0),
        run("b", benchmark="b2", mu=3.0),
    ]
    res = cmp.Results(tuple(runs))
    md = res.to_markdown(dominance=True)
    assert "Pareto front: a." in md and "not ranked: c (refuted" in md
    assert "| 1 | a |  | > |" in md
    assert "Dominance" not in res.to_markdown()  # the matrix is opt-in
    md = res.to_markdown()
    assert "*Scores on `b` (model)*" in md
    assert "| a * | 1 (best) | 2 (best) | 2 (best) | yes |" in md
    assert "| b | 1 (best) | 3 (+50%) | 3 (+50%) | yes |" in md
    # a method not ranked gets no common-region value (the region is the ranked ones')
    assert "| c | 1 (best) |  | 1 (-50%) | not ranked: refuted: soundness_rate = 0.5 |" in md
    assert "Scores" not in res.to_markdown(scores=False)
    doc = json.loads(res.to_json())
    assert {d["benchmark"] for d in doc["dominance"]} == {"b", "b2"}
    counts = res.dominance_counts()
    assert "| a | 2 | 1 | 1 | 1 |" in counts and "| b | 2 | 1 | 1 | 1 |" in counts


def test_quick_comparison_dominance_is_a_strict_partial_order():
    res = cmp.compare(["scalar_map_thesis", "lorenz_tac", "acc2d_l4dc"])
    ds = res.dominances()
    assert ds
    for d in ds:
        assert d.front or not d.methods
        for (a, b), p in d.pairs.items():
            back = d.verdict(b, a)
            flip = {"dominates": "dominated", "dominated": "dominates"}
            assert back == flip.get(p.verdict, p.verdict)
        for m in d.methods:
            r = [x for x in res.ok() if x.method == m and x.benchmark == d.benchmark]
            assert not any(x.refuted or x.vacuous for x in r)
        # no cycle a > b > c > a
        dom_ = {(a, b) for (a, b), p in d.pairs.items() if p.verdict == "dominates"}
        for a, b in dom_:
            for c in d.methods:
                if (b, c) in dom_:
                    assert (c, a) not in dom_


def test_review_findings_gate_with_groups_and_non_deterministic_claims():
    pac = cmp.GuaranteeSummary("model_containment", confidence=0.9)
    # an unsound probabilistic run is not ranked against deterministic ones by default,
    # and is marked as not gated
    runs = [run("good", mu=2.0), replace(run("pac", mu=1.0, soundness_rate=0.3), guarantee=pac)]
    ds = cmp.Results(tuple(runs)).dominances(criteria=["mu"])
    assert len(ds) == 2
    det = next(d for d in ds if "deterministic" in d.group)
    prob = next(d for d in ds if "probabilistic" in d.group)
    assert det.front == ("good",) and prob.unchecked == ("pac",)
    assert "soundness not gated: pac" in prob.to_markdown()
    # an error in one seed excludes the method in every group
    runs = [
        run("A", 0, mu=2.0),
        cmp.Run("A", "b", "model", "error", budget=cmp.Budget(seed=1)),
        run("B", 0, mu=3.0),
        cmp.Run("B", "b", "model", "error", budget=cmp.Budget(seed=1)),
        run("C", 0, mu=4.0),
        run("C", 1, mu=4.0),
    ]
    ds = cmp.Results(tuple(runs)).dominances(criteria=["mu"])
    assert len(ds) == 1  # no group of error runs only
    assert ds[0].methods == ("C",) and set(ds[0].excluded) == {"A", "B"}
    # a method whose guarantee kind differs between seeds is ranked in no group
    runs = [
        run("D", 0, mu=1.0),
        replace(run("D", 1, mu=1.0), guarantee=pac),
        run("C", 0, mu=4.0),
        run("C", 1, mu=4.0),
    ]
    ds = cmp.Results(tuple(runs)).dominances(criteria=["mu"])
    assert all("D" not in d.methods for d in ds)
    assert all("several groups" in d.excluded["D"] for d in ds)


def test_retire_twice_and_render_after_unregister():
    cmp.retire_criterion("mu")
    try:
        with pytest.raises(ValueError, match="not a criterion"):
            cmp.retire_criterion("mu")
    finally:
        cmp.register_metric(
            replace(cmp.metrics()["mu"], family="tightness", kind="semantic"),
            replace_existing=True,
        )
    assert cmp.metrics()["mu"].scored
    fam = cmp.register_family(cmp.Family("test_f", "t"))
    c = cmp.register_criterion(cmp.Criterion("test_c", "t", better="lower", family="test_f"))
    d = dom([run("a", test_c=1.0), run("b", test_c=2.0)], criteria=["test_c"])
    _core._METRICS.pop(c.name)
    _core._FAMILIES.pop(fam.name)
    assert "test_c (lower)" in d.to_markdown()


def test_soft_criteria_compare_means_and_mark_verdicts():
    assert cmp.metrics()["runtime_s"].soft and not cmp.metrics()["mu"].soft
    # a beats b on mu; b is faster: incomparable, and only because of the soft timing
    runs = [run("a", mu=2.0, runtime_s=5.0), run("b", mu=3.0, runtime_s=0.1)]
    d = dom(runs, criteria=["mu", "runtime_s"])
    p = d.pairs[("a", "b")]
    assert p.verdict == "incomparable" and p.soft
    assert set(d.front) == {"a", "b"} and d.front_hard == ("a",)
    md = d.to_markdown()
    assert "∥~" in md and "Without the soft criteria (noisy timings): a." in md
    assert json.loads(json.dumps(d.as_dict()))["front_hard"] == ["a"]
    # over seeds a soft criterion compares means (worst-vs-median would call this a tie)
    a = [run("A", s, runtime_s=v) for s, v in enumerate((1.0, 1.0, 4.0))]
    b = [run("B", s, runtime_s=v) for s, v in enumerate((3.0, 3.0, 3.0))]
    assert dom(a + b, criteria=["runtime_s"]).verdict("A", "B") == "dominates"


def test_timing_repeats_average_the_run_time():
    calls = []

    @cmp.register("test.timed", task="model", replace_existing=True)
    def _(view, ctx):
        calls.append(1)
        return cmp.Outcome(cmp.GuaranteeSummary("none"))

    try:
        b = cmp.Budget(n_data=10, n_test=10, options={"timing_repeats": 3})
        r = cmp.run_method("test.timed", "scalar_map_thesis", b)
        assert r.status == "ok" and len(calls) == 3 and r.metrics["runtime_s"] >= 0
    finally:
        cmp.unregister("test.timed")


def test_command_line_timing_repeats(capsys):
    from ddma.comparison.__main__ import main

    argv = ["--benchmarks", "scalar_map_thesis", "--methods", "ddma.growth_map"]
    assert main([*argv, "--timing-repeats", "2"]) == 0
    out = capsys.readouterr().out
    assert "Scores on" in out and "Dominance over all entries" not in out
    assert main([*argv, "--dominance"]) == 0
    assert "Dominance over all entries" in capsys.readouterr().out


def test_score_table_gaps_groups_and_integers():
    from ddma.comparison._criteria import _score_cell

    assert _score_cell(4.0, 2.0, "lower") == "4 (+100%)"
    assert _score_cell(30.0, 2.0, "lower") == "30 (×15)"
    assert _score_cell(0.2, 0.4, "higher") == "0.2 (-50%)"
    assert _score_cell(0.4, 0.4, "higher") == "0.4 (best)"
    assert _score_cell(None, 0.4, "higher") == ""
    pac = cmp.GuaranteeSummary("model_containment", confidence=0.99)
    runs = [
        run("det", mu=2.0, n_samples=1000),
        replace(run("pac", mu=4.0, n_samples=500), guarantee=pac),
    ]
    md = cmp.Results(tuple(runs)).to_markdown()
    # one table per benchmark, both groups in it, gaps against the best over all groups
    assert md.count("*Scores on") == 1
    det = (
        "| det * | 1 (best) | 2 (best) | 2 (best) | 1,000 (+100%) | "
        "data track, deterministic guarantee"
    )
    assert det + " | yes |" in md
    # mu_common is measured on each group's own region, so its gap is taken within the group
    pac_row = "pac * | 1 (best) | 4 (best) | 4 (+100%) | 500 (best) | data track, probabilistic"
    assert pac_row in md
    assert "not gated" in md


def test_a_method_failing_everywhere_stays_listed_when_grouped():
    pac = cmp.GuaranteeSummary("model_containment", confidence=0.99)
    runs = [
        run("det", mu=2.0),
        replace(run("pac", mu=3.0), guarantee=pac),
        cmp.Run("broken", "b", "model", "error", message="boom"),
    ]
    ds = cmp.Results(tuple(runs)).dominances(criteria=["mu"])
    listed = [d for d in ds if "broken" in d.excluded]
    assert len(listed) == 1 and listed[0].excluded["broken"] == "ok in 0/1 runs"


def _pw(*values):
    """Per-point mu values (None: no bounds at that test point)."""
    return {"mu": np.array([np.nan if v is None else v for v in values], float)}


def test_common_region_mu_does_not_reward_declining_hard_points():
    # "picky" bounds only the easy half (mu 2 there) and so has the lower own-region mu;
    # on the common region (the easy half) "full" is tighter (1.5)
    picky = run("picky", mu=2.0, bounded_fraction=0.5, pointwise=_pw(2, 2, None, None))
    full = run("full", mu=5.25, pointwise=_pw(1.5, 1.5, 9, 9))
    d = dom([picky, full])
    assert "mu" not in d.criteria and "mu" in d.reported
    assert d.scores["picky"]["mu_common"] == 2.0 and d.scores["full"]["mu_common"] == 1.5
    assert d.scores["picky"]["mu"] == 2.0  # own region still shown
    assert d.common == {"mu_common": 0.5}
    assert d.verdict("full", "picky") == "dominates"  # tighter and covers more
    md = d.score_table()
    assert "50 % of them" in md and "mu: shown, not used for the Pareto front" in md


def test_common_region_pairwise_in_dominance_all_methods_in_scores():
    a = run("a", mu=2.0, pointwise=_pw(2, 2, 2, 2, 2, 2, 2, 2, 2, 2))
    b = run("b", mu=3.0, pointwise=_pw(3, 3, 3, 3, 3, 3, 3, 3, 3, 1))
    # c bounds only the last point, where b is tightest
    c = run("c", mu=2.5, bounded_fraction=0.1, pointwise=_pw(*[None] * 9, 2.5))
    d = dom([a, b, c], criteria=["mu_common"])
    # pair (a, b) uses the region common to a and b only: c changes nothing there
    assert d.verdict("a", "b") == "dominates"
    assert dom([a, b], criteria=["mu_common"]).verdict("a", "b") == "dominates"
    # the score table uses the region common to all three: the last point only
    assert d.common["mu_common"] == pytest.approx(0.1)
    assert d.scores["b"]["mu_common"] == 1.0 and d.scores["a"]["mu_common"] == 2.0


def test_common_region_below_minimum_is_not_compared():
    a = run("a", mu=2.0, pointwise=_pw(*[2] * 19, None))
    b = run("b", mu=1.0, bounded_fraction=0.05, pointwise=_pw(*[None] * 19, 1))
    d = dom([a, b], criteria=["mu_common"])
    p = d.pairs[("a", "b")]
    assert p.missing == ("mu_common",) and p.verdict == "not comparable"
    assert "mu_common" not in d.scores["a"] and d.common["mu_common"] == 0.0
    assert "below the 10 % minimum, not scored" in d.score_table()
    # a method without per-point values takes no part and does not shrink the region
    e = run("e", mu=None)
    vals, fracs = cmp.common_region_values(cmp.common_criteria()["mu_common"], {"a": [a], "e": [e]})
    assert vals == {"a": [2.0]} and fracs == [0.95]


def test_common_region_per_seed_and_mismatched_test_points():
    a = [run("a", s, mu=2.0, pointwise=_pw(2, 2)) for s in range(3)]
    b = [run("b", s, mu=3.0, pointwise=_pw(3, 3)) for s in range(3)]
    d = dom(a + b, criteria=["mu_common"])
    assert d.verdict("a", "b") == "dominates" and d.scores["b"]["mu_common"] == 3.0
    # different test points (sizes) for one seed: the criterion is not computed
    odd = run("b", 0, mu=3.0, pointwise=_pw(3, 3, 3))
    cc = cmp.common_criteria()["mu_common"]
    assert cmp.common_region_values(cc, {"a": a[:1], "b": [odd]}) == ({"a": [], "b": []}, [])
    d = dom([a[0], odd], criteria=["mu_common"])
    assert d.pairs[("a", "b")].missing == ("mu_common",)
    assert "do not share their test points" in d.score_table()
    # a method without per-point values in one of its seeds does not report the
    # criterion (as for ordinary criteria) and does not shrink the others' region
    b_part = [*b[:2], run("b", 2, mu=3.0, pointwise={})]
    vals, _ = cmp.common_region_values(cc, {"a": a, "b": b_part})
    assert set(vals) == {"a"}
    assert dom(a + b_part, criteria=["mu_common"]).pairs[("a", "b")].missing == ("mu_common",)
    # two runs of one method on the same test points: not silently reduced to one
    assert cmp.common_region_values(cc, {"a": [a[0], a[0]]}) == ({}, [])


def test_common_region_small_in_one_seed_only():
    a = [run("a", s, mu=2.0, pointwise=_pw(*[2] * 20)) for s in range(2)]
    b = [
        run("b", 0, mu=1.0, pointwise=_pw(*[1] * 18, None, None)),
        run("b", 1, mu=1.0, bounded_fraction=0.05, pointwise=_pw(*[None] * 19, 1)),
    ]
    d = dom(a + b, criteria=["mu_common"])
    assert d.common["mu_common"] == pytest.approx(0.05)  # the smallest over the seeds
    assert "mu_common" not in d.scores["a"]
    assert "5 % of them; below the 10 % minimum, not scored" in d.score_table()


def test_common_criterion_registry():
    with pytest.raises(ValueError, match="register the metric"):
        cmp.register_common_criterion(cmp.CommonRegionCriterion("test_nope", "x"))
    with pytest.raises(ValueError, match="min_fraction"):
        cmp.CommonRegionCriterion("mu_common", "mu", min_fraction=2.0)
    assert cmp.common_criteria()["mu_common"].pointwise == "mu"


def test_model_task_keeps_per_point_mu_out_of_metrics_and_json():
    res = cmp.compare(["scalar_map_thesis"], methods=["ddma.growth_map"])
    (r,) = res.ok()
    assert "pointwise" not in r.metrics and "pointwise" not in r.as_dict()
    pw = r.pointwise["mu"]
    assert pw.shape == (r.budget.n_test,)
    assert np.nanmean(pw) == pytest.approx(r.metrics["mu"])
    doc = json.loads(res.to_json())
    assert doc["dominance"][0]["common_region_fraction"] == {"mu_common": 1.0}


def test_every_builtin_method_states_its_complexity_with_sources():
    import re
    from pathlib import Path

    bib = Path(__file__).resolve().parents[1] / "docs" / "references.bib"
    keys = set(re.findall(r"@\w+\{([^,]+),", bib.read_text()))
    for m in cmp.methods():
        assert m.name.startswith("ddma.") and m.complexity is not None, m.name
        for st in m.complexity.steps:
            assert st.cost.startswith("O(") or "linear programs" in st.cost, (m.name, st)
            if st.source is not None:
                assert st.source.key in keys and st.source.location, (m.name, st)
            else:
                assert st.unproven and "derived, new, unproven" in st.describe()


def test_complexity_record_and_score_table_column():
    with pytest.raises(ValueError, match="at least one step"):
        cmp.Complexity(())
    cited = cmp.ComplexityStep("build", "O(K)", cmp.Citation("key", "Prop. 1"))
    own = cmp.ComplexityStep("query", "O(|Q|)")
    c = cmp.Complexity([cited, own])
    assert c.unproven and not cited.unproven
    assert c.describe() == "build O(K) [key, Prop. 1]; query O(|Q|) [derived, new, unproven]"
    assert c.short() == "build O(K); query O(|Q|)†"
    runs = [replace(run("test.cx", mu=2.0), complexity=c), run("other", mu=3.0)]
    md = cmp.Results(tuple(runs)).to_markdown()
    assert "| cost: complexity |" in md
    assert "| build O(K); query O(\\|Q\\|)† |" in md  # pipes escaped in the cell
    assert "  - build O(K) [key, Prop. 1] (test.cx)" in md and "† derived by ddma" in md
    d = cmp.Results(tuple(runs)).dominance("model", "b")
    assert d.as_dict()["complexity"] == {"test.cx": c.as_list()}
    assert d.as_dict()["complexity"]["test.cx"][1]["unproven"]
    # the complexity travels with the run, not with the (changeable) registry
    r = cmp.compare(["scalar_map_thesis"], methods=["ddma.growth_map"]).runs[0]
    assert r.complexity is cmp.get_method("ddma.growth_map").complexity
    runs = [run("test.cx", mu=2.0), run("other", mu=3.0)]
    assert "complexity" not in cmp.Results(tuple(runs)).to_markdown()
