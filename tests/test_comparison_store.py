"""Result store of the comparison harness (ddma.comparison.ResultStore): runs are loaded
instead of recomputed, the computed sets are kept, and stored sets reproduce the metrics."""

import json
import pickle
from dataclasses import replace

import numpy as np
import pytest

from ddma import comparison as cmp
from ddma.benchmarks import get as cmp_bm
from ddma.comparison import _store

SAFE = ("acc2d_l4dc", "ddma.symbolic.monotone")
SAOUD = ("vehicle_ct_saoud", "ddma.symbolic.monotone")
COURSE = "vehicle_reach_course"


def _course_budget():
    b = cmp.default_budget(COURSE, "full")
    return replace(b, options={**b.options, "workers": None})


def _same_metrics(a, b):
    for k, v in a.metrics.items():
        if k == "runtime_s":
            continue
        w = b.metrics[k]
        if isinstance(v, float) and np.isnan(v):
            assert np.isnan(w), k
        else:
            assert v == w, k


class Thing:
    """A small result that no codec knows (kept whole)."""

    def __init__(self, n):
        self.n = n

    def contains(self, x):
        return np.zeros(len(np.atleast_2d(x)), bool)

    def safe_input(self, x):
        return None


@pytest.fixture
def counting():
    """A registered method that counts its runs and returns a small object."""
    calls = []

    def run(view, ctx):
        calls.append(1)
        return cmp.Outcome(cmp.GuaranteeSummary("specification_satisfied"), Thing(len(calls)))

    cmp.register("test.counting", "invariant_set", version="1")(run)
    yield calls
    cmp.unregister("test.counting")


def test_second_run_is_loaded_not_computed(tmp_path, counting):
    store = cmp.ResultStore(tmp_path)
    r1 = cmp.compare(["acc2d_l4dc"], ["test.counting"], store=store)
    r2 = cmp.compare(["acc2d_l4dc"], ["test.counting"], store=tmp_path)
    assert len(counting) == 1
    assert "loaded from the result store" in r2.runs[0].message
    assert r2.runs[0].metrics["runtime_s"] == r1.runs[0].metrics["runtime_s"]
    _same_metrics(r1.runs[0], r2.runs[0])
    # no codec knows Thing: kept whole (small) and loads as it was
    (entry,) = store.entries()
    assert entry.has_result and entry.result().n == 1


def test_key_changes_with_version_seed_and_options_not_workers(tmp_path, counting):
    store = cmp.ResultStore(tmp_path)
    b = cmp.default_budget("acc2d_l4dc")
    cmp.compare(["acc2d_l4dc"], ["test.counting"], b, store=store)
    # an execution option does not change the key
    cmp.compare(["acc2d_l4dc"], ["test.counting"], replace(b, options={"workers": 4}), store=store)
    assert len(counting) == 1
    cmp.compare(["acc2d_l4dc"], ["test.counting"], replace(b, seed=1), store=store)
    assert len(counting) == 2
    cmp.compare(["acc2d_l4dc"], ["test.counting"], replace(b, n_test=999), store=store)
    assert len(counting) == 3
    m = cmp.get_method("test.counting")
    cmp.register("test.counting", "invariant_set", version="2", replace_existing=True)(m.run)
    cmp.compare(["acc2d_l4dc"], ["test.counting"], b, store=store)
    assert len(counting) == 4
    assert len(store.entries()) == 4


def test_refresh_recomputes_and_replaces(tmp_path, counting):
    store = cmp.ResultStore(tmp_path)
    cmp.compare(["acc2d_l4dc"], ["test.counting"], store=store)
    cmp.compare(["acc2d_l4dc"], ["test.counting"], store=store, refresh=["test.counting"])
    cmp.compare(["acc2d_l4dc"], ["test.counting"], store=store, refresh=True)
    assert len(counting) == 3
    (entry,) = store.entries()
    assert entry.result().n == 3


def test_failing_lookup_does_not_stop_the_comparison(tmp_path, counting, monkeypatch):
    store = cmp.ResultStore(tmp_path)

    def broken(method, context):
        raise NotImplementedError("no data draw for this entry")

    monkeypatch.setattr(store, "get", broken)
    (r,) = cmp.compare(["acc2d_l4dc"], ["test.counting"], store=store).runs
    assert r.status == "ok" and len(counting) == 1


def test_knowledge_is_part_of_the_key(tmp_path, counting):
    from ddma.comparison import _knowledge

    store = cmp.ResultStore(tmp_path)
    cmp.compare(["acc2d_l4dc"], ["test.counting"], store=store)
    old = _knowledge._KNOWN.get("acc2d_l4dc")
    k = cmp.knowledge(cmp_bm("acc2d_l4dc"))
    try:
        cmp.register_knowledge("acc2d_l4dc", lambda b: replace(k, origin=k.origin + " (new)"))
        cmp.compare(["acc2d_l4dc"], ["test.counting"], store=store)
    finally:
        if old is None:
            _knowledge._KNOWN.pop("acc2d_l4dc", None)
        else:
            _knowledge._KNOWN["acc2d_l4dc"] = old
    assert len(counting) == 2


def test_loaded_run_notes_other_execution_options(tmp_path, counting):
    store = cmp.ResultStore(tmp_path)
    b = cmp.default_budget("acc2d_l4dc")
    cmp.compare(["acc2d_l4dc"], ["test.counting"], b, store=store)
    (r,) = cmp.compare(
        ["acc2d_l4dc"], ["test.counting"], replace(b, options={"timing_repeats": 5}), store=store
    ).runs
    assert len(counting) == 1
    assert "runtime_s was measured with timing_repeats=None" in r.message


def test_refresh_names_are_checked(tmp_path, counting):
    store = cmp.ResultStore(tmp_path)
    cmp.compare(["acc2d_l4dc"], ["test.counting"], store=store)
    cmp.compare(["acc2d_l4dc"], ["test.counting"], store=store, refresh="test.counting")
    assert len(counting) == 2
    with pytest.raises(ValueError, match="not compared"):
        cmp.compare(["acc2d_l4dc"], ["test.counting"], store=store, refresh=["ddma.nope"])


def test_reevaluate_drops_task_metrics_the_new_evaluation_lacks(tmp_path):
    store = cmp.ResultStore(tmp_path)
    cmp.compare([SAFE[0]], [SAFE[1]], store=store)
    (entry,) = store.entries()
    state = pickle.loads((entry.path / "run.pkl").read_bytes())
    state["metrics"]["invariance_violation_rate"] = 0.5  # a stale task metric
    state["metrics"]["n_abstract_states"] = 123  # the method's own: kept
    (entry.path / "run.pkl").write_bytes(pickle.dumps(state))
    again = store.reevaluate(entry)
    assert again.metrics["invariance_violation_rate"] == 0.0
    assert again.metrics["n_abstract_states"] == 123


def test_entries_skip_unfinished_folders(tmp_path):
    store = cmp.ResultStore(tmp_path)
    cmp.compare([SAFE[0]], [SAFE[1]], store=store)
    (entry,) = store.entries()
    tmp = entry.path.parent / ".tmp-x"
    tmp.mkdir()
    (tmp / "run.json").write_text((entry.path / "run.json").read_text())
    assert len(store.entries()) == 1


def test_errors_and_not_applicable_are_not_stored(tmp_path):
    def boom(view, ctx):
        raise RuntimeError("boom")

    cmp.register("test.boom", "invariant_set")(boom)
    try:
        store = cmp.ResultStore(tmp_path)
        res = cmp.compare(["acc2d_l4dc", "scalar_map_thesis"], ["test.boom"], store=store)
        assert {r.status for r in res.runs} == {"error", "not_applicable"}
        assert store.entries() == []
    finally:
        cmp.unregister("test.boom")


def test_unpicklable_result_keeps_the_run(tmp_path):
    def run(view, ctx):
        res = type("Local", (), {"contains": lambda self, x: np.zeros(len(x), bool)})()
        res.f = lambda x: x  # a lambda cannot be pickled
        return cmp.Outcome(cmp.GuaranteeSummary("specification_satisfied"), res)

    cmp.register("test.lambda", "invariant_set")(run)
    try:
        store = cmp.ResultStore(tmp_path)
        (r,) = cmp.compare(["acc2d_l4dc"], ["test.lambda"], store=store).runs
        assert r.status == "ok"
        (entry,) = store.entries()
        assert not entry.has_result and entry.set() is None
        assert any("result not kept" in n for n in entry.info["notes"])
    finally:
        cmp.unregister("test.lambda")


@pytest.mark.parametrize("bid, method", [SAFE, SAOUD])
def test_stored_set_reproduces_the_safety_metrics(tmp_path, bid, method):
    store = cmp.ResultStore(tmp_path)
    (fresh,) = cmp.compare([bid], [method], store=store).runs
    (entry,) = store.entries()
    assert entry.info["portable"] and not entry.has_result  # the set form, not the whole
    again = store.reevaluate(entry)
    _same_metrics(fresh, again)
    for k, v in fresh.pointwise.items():
        np.testing.assert_array_equal(v, entry.pointwise()[k])


def test_grid_codec_matches_the_original_set_and_controller(tmp_path):
    captured = {}
    m = cmp.get_method("ddma.symbolic.flow_bound")

    def run(view, ctx):
        out = m.run(view, ctx)
        captured["result"] = out.result
        return out

    cmp.register("test.flow", "reach_avoid", access="model")(run)
    try:
        store = cmp.ResultStore(tmp_path)
        (fresh,) = cmp.compare([COURSE], ["test.flow"], _course_budget(), store=store).runs
        assert fresh.metrics["winning_fraction"] > 0.5
        (entry,) = store.entries()
        g = entry.set()
        assert isinstance(g, cmp.GridWinningSet)
        orig = captured["result"]
        X = orig.X
        rng = np.random.default_rng(0)
        x = rng.uniform(X.lo, X.hi, size=(4000, 3))
        np.testing.assert_array_equal(g.contains(x), orig.contains(x))
        n_input = 0
        for xi in x[orig.contains(x)][:300]:
            a, b = g.safe_input(xi), orig.safe_input(xi)
            assert (a is None) == (b is None)  # target cells need no input
            if b is not None:
                np.testing.assert_allclose(a, b)
                n_input += 1
        assert n_input > 50
        assert g.safe_input(x[~orig.contains(x)][0]) is None
        # the closed-loop metrics come out the same from the stored arrays
        _same_metrics(fresh, store.reevaluate(entry))
        size = sum(f.stat().st_size for f in entry.path.iterdir())
        assert size < 200_000  # set and controller only, no abstraction
    finally:
        cmp.unregister("test.flow")


def test_full_level_keeps_the_abstraction(tmp_path):
    store = cmp.ResultStore(tmp_path, level="full")
    cmp.compare([COURSE], ["ddma.symbolic.flow_bound"], _course_budget(), store=store)
    (entry,) = store.entries()
    assert entry.has_result
    arrays, meta = entry.portable("grid_cells")
    assert {"enabled", "first", "last"} <= set(arrays)
    assert arrays["first"].dtype == np.uint8  # compact index boxes
    assert meta["abstraction"] == "FlowBoundAbstraction"


def test_scores_level_keeps_only_the_record(tmp_path):
    store = cmp.ResultStore(tmp_path, level="scores")
    cmp.compare([SAFE[0]], [SAFE[1]], store=store)
    (entry,) = store.entries()
    assert sorted(entry.info["files"]) == ["run.pkl"]
    assert entry.set() is None
    with pytest.raises(ValueError, match="no set was kept"):
        store.reevaluate(entry)
    assert entry.run().metrics["safe_set_fraction"] > 0


def test_run_json_records_key_and_provenance(tmp_path):
    store = cmp.ResultStore(tmp_path)
    cmp.compare([SAFE[0]], [SAFE[1]], store=store)
    (entry,) = store.entries()
    info = json.loads((entry.path / "run.json").read_text())
    assert info["key"] == entry.path.name
    assert info["components"]["method"] == SAFE[1]
    assert info["components"]["seed"] == 0
    assert "workers" not in info["components"]["options"]
    assert info["provenance"]["ddma_version"]
    assert info["run"]["metrics"]["safe_set_fraction"] > 0


def test_import_json_needs_the_method_version(tmp_path, counting):
    res = cmp.compare(["acc2d_l4dc"], ["test.counting"])
    data = json.loads(res.to_json())
    for d in data["runs"]:
        del d["method_version"]  # a file written before versions were recorded
    path = tmp_path / "old.json"
    path.write_text(json.dumps(data))
    store = cmp.ResultStore(tmp_path / "store")
    with pytest.raises(ValueError, match="method_version"):
        store.import_json(path)
    assert len(store.import_json(path, assume_current_version=True)) == 1


def test_import_keeps_the_whole_guarantee_and_missing_capabilities(tmp_path):
    g = cmp.GuaranteeSummary(
        "specification_satisfied",
        relation="feedback_refinement",
        relation_left="abstract",
        confidence=0.99,
        conditional=True,
        sources=(cmp.Citation("reissig2017feedback", "Thm. VI.3"),),
        unproven=True,
        results=("R-0027",),
    )

    def run(view, ctx):
        return cmp.Outcome(g, object())  # no contains: vacuous by a missing capability

    cmp.register("test.guarantee", "invariant_set", version="7")(run)
    try:
        res = cmp.compare(["acc2d_l4dc"], ["test.guarantee"])
        (orig,) = res.runs
        assert orig.vacuous
        path = tmp_path / "s.json"
        res.to_json(path)
        (entry,) = cmp.ResultStore(tmp_path / "st").import_json(path)
        assert entry.info["components"]["method_version"] == "7"
        back = entry.run()
        assert back.guarantee.kind == orig.guarantee.kind == "conditional"
        assert back.guarantee.status == orig.guarantee.status
        assert back.guarantee.results == orig.guarantee.results
        assert back.missing == orig.missing and back.vacuous == orig.vacuous
    finally:
        cmp.unregister("test.guarantee")


def test_import_json_then_reuse(tmp_path, counting):
    res = cmp.compare(["acc2d_l4dc"], ["test.counting"])
    path = tmp_path / "scores.json"
    res.to_json(path, preset="quick")
    store = cmp.ResultStore(tmp_path / "store")
    (entry,) = store.import_json(path, note="test")
    assert entry.info["level"] == "scores" and entry.info["imported_from"] == str(path)
    loaded = cmp.compare(["acc2d_l4dc"], ["test.counting"], store=store)
    assert len(counting) == 1  # the imported scores are reused
    assert loaded.runs[0].guarantee.claim == "specification_satisfied"


def test_pack_and_unpack(tmp_path):
    store = cmp.ResultStore(tmp_path / "a")
    cmp.compare([SAFE[0]], [SAFE[1]], store=store)
    tar = store.pack(tmp_path / "runs.tar")
    other = cmp.ResultStore(tmp_path / "b")
    (added,) = other.unpack(tar)
    assert added.key == store.entries()[0].key
    assert other.unpack(tar) == []  # existing entries kept
    _same_metrics(store.entries()[0].run(), added.run())


def test_unpack_refuses_unsafe_paths(tmp_path):
    import io
    import tarfile

    tar = tmp_path / "bad.tar"
    with tarfile.open(tar, "w") as t:
        data = b"x"
        info = tarfile.TarInfo("../../evil/run.json")
        info.size = len(data)
        t.addfile(info, io.BytesIO(data))
    with pytest.raises(ValueError, match="unsafe"):
        cmp.ResultStore(tmp_path / "s").unpack(tar)


def test_register_codec_is_open():
    with pytest.raises(ValueError, match="already registered"):
        cmp.register_codec(cmp.codecs()["grid_cells"])
    with pytest.raises(ValueError, match="codec name"):
        cmp.register_codec(cmp.Codec("bad name", lambda r: False, lambda r, level: ({}, {})))
    with pytest.raises(ValueError, match="level"):
        cmp.ResultStore("x", level="everything")


def test_run_state_round_trip_pickles():
    (r,) = cmp.compare([SAFE[0]], [SAFE[1]]).runs
    state = pickle.loads(pickle.dumps(_store._run_state(r)))
    back = _store._run_from_state(state, r.pointwise)
    assert back == r


def test_command_line(tmp_path, capsys):
    from ddma.comparison.__main__ import main
    from ddma.comparison.store import main as store_main

    d = str(tmp_path / "s")
    args = ["--benchmarks", SAFE[0], "--methods", SAFE[1], "--store", d, "--no-scores"]
    assert main(args) == 0
    assert main(args) == 0
    err = capsys.readouterr().err
    assert "(stored)" in err
    assert store_main(["list", d]) == 0
    assert SAFE[1] in capsys.readouterr().out
    assert store_main(["table", d]) == 0
    assert "safe_set_fraction" in capsys.readouterr().out


# ----------------------------------------------------------------------------- figures


def test_projected_fraction_of_a_known_set():
    from ddma.comparison.figures import projected_fraction

    # x3 below x1: at x1 = 0.25 a quarter of the x3 samples is in the set
    xs, ys, F = projected_fraction(
        lambda x: x[:, 2] < x[:, 0], [0, 0, 0], [1, 1, 1], axes=(0, 1), resolution=4, hidden=8
    )
    np.testing.assert_allclose(F[0], [0.125, 0.375, 0.625, 0.875])
    assert F.shape == (4, 4)


def test_figures_from_stored_runs(tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    from ddma.comparison import figures

    store = cmp.ResultStore(tmp_path)
    cmp.compare([SAOUD[0]], [SAOUD[1], "ddma.monotone_envelope"], store=store)
    fig = figures.plot_sets(store.entries())
    assert len([a for a in fig.axes if a.get_visible()]) == 2
    fig.savefig(tmp_path / "sets.png")
    fig = figures.plot_scores(store.results())
    fig.savefig(tmp_path / "scores.pdf")
    assert (tmp_path / "sets.png").stat().st_size > 1000
    # colour follows the method, not its rank
    c = figures.method_color(SAOUD[1])
    figures.plot_scores(store.results(), criteria=["safe_set_fraction"])
    assert figures.method_color(SAOUD[1]) == c


def test_figure_of_a_3d_winning_set(tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    from ddma.comparison import figures

    store = cmp.ResultStore(tmp_path)
    cmp.compare([COURSE], ["ddma.symbolic.flow_bound"], _course_budget(), store=store)
    fig = figures.plot_sets(store.entries(), resolution=60, hidden=4)
    assert any("share of" in a.get_ylabel() for a in fig.axes)  # the colour bar
    with pytest.raises(ValueError, match="no sets"):
        figures.plot_sets([])


def test_score_figure_never_marks_a_refuted_run_best(tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    from ddma.comparison import figures

    (r,) = cmp.compare([SAFE[0]], [SAFE[1]]).runs
    bad = replace(
        r,
        method="test.refuted",
        metrics={**r.metrics, "safe_set_fraction": 0.99, "invariance_violation_rate": 0.1},
    )
    assert bad.refuted
    fig = figures.plot_scores(cmp.Results((r, bad)), criteria=["safe_set_fraction"])
    texts = [t.get_text().strip() for t in fig.axes[0].texts]
    assert "refuted" in texts and texts.count("best") == 1
