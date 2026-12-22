"""Markov models with memory (Banse, Romao, Abate, Jungers 2023; R-0106)."""

import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

from ddma.core import Signal, history_abstraction
from ddma.methods.memory_markov import (
    MemoryMarkovModel,
    behaviour_distance,
    choose_memory,
    memory_markov_model,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "reproductions"))
import l4dc2023_banse as paper  # noqa: E402


def random_signals(rng, runs=6, n=14, symbols=3):
    """Outputs with a preference for some moves, so that several words never occur."""
    P = rng.dirichlet(np.full(symbols, 0.4), size=symbols)
    out = []
    for _ in range(runs):
        y = [rng.integers(symbols)]
        for _ in range(n - 1):
            y.append(rng.choice(symbols, p=P[y[-1]]))
        out.append(Signal(np.array(y, float)))
    return out


def behaviour(model, n):
    """All words of n outputs with a positive probability, by enumeration."""
    words = itertools.product(model.alphabet[:, 0], repeat=n)
    p = {w: model.word_probability(np.array(w)) for w in words}
    return {w: q for w, q in p.items() if q > 0}


# ------------------------------------------------------------------------- the model


def test_counts_by_hand():
    # windows of two outputs: 01, 10, 00, 01 and 10, 01; the last output has no successor
    model = memory_markov_model([Signal([0, 1, 0, 0, 1]), Signal([1, 0, 1])], 1)
    assert model.words.tolist() == [[0], [1]] and model.n_windows == 6
    dense = np.array([model.transitions.row(q) for q in range(2)])
    np.testing.assert_allclose(dense, [[1 / 4, 3 / 4], [1, 0]])
    np.testing.assert_allclose(model.initial, [0.5, 0.5])
    assert model.word_probability([0, 1, 0]) == pytest.approx(0.5 * 0.75)
    assert model.word_probability([1, 1]) == 0 and model.word_probability([7]) == 0
    assert model.state_of([1]) == 1 and model.state_of([5]) == -1


@pytest.mark.parametrize("length", [1, 2, 3])
def test_words_add_up_and_follow_the_formula(length):
    signals = random_signals(np.random.default_rng(length))
    model = memory_markov_model(signals, length)
    ys = [tuple(s.outputs[:, 0]) for s in signals]

    def count(w):
        return sum(y[t : t + len(w)] == w for y in ys for t in range(len(y) - len(w) + 1))

    def continued(w):
        return sum(count((*w, a)) for a in model.alphabet[:, 0])

    for w in itertools.product(model.alphabet[:, 0], repeat=length + 2):
        p = np.mean([y[:length] == w[:length] for y in ys])
        for t in range(2):
            c = continued(w[t : t + length])
            p *= count(w[t : t + length + 1]) / c if c else 0
        assert model.word_probability(np.array(w)) == pytest.approx(p)
    if not model.dead_ends.size:
        assert sum(behaviour(model, length + 2).values()) == pytest.approx(1)


def test_dead_end_loses_probability():
    model = memory_markov_model([Signal([0, 0, 1]), Signal([0, 2, 0])], 1)
    assert model.words[model.dead_ends].tolist() == [[1]]
    total = sum(behaviour(model, 3).values())
    assert total < 1
    d = behaviour_distance(model, memory_markov_model(Signal([0, 0, 0]), 1), 3)
    assert (d.lost_a, d.lost_b) == (pytest.approx(1 - total), 0)
    back = behaviour_distance(memory_markov_model(Signal([0, 0, 0]), 1), model, 3)
    assert (back.lost_a, back.lost_b) == (d.lost_b, d.lost_a)


def test_choose_memory_counts_what_dead_ends_lose():
    """Memory 1 gives the only observed first word 0.38 and loses 0.60 in the last output."""
    signals = [Signal([0] * 20 + [1])]
    d = behaviour_distance(memory_markov_model(signals, 1), memory_markov_model(signals, 20), 20)
    assert d.value < 0.05 and d.lost_a > 0.6
    found = choose_memory(signals, 20, 0.05)
    assert found.distances[0] == pytest.approx(d.value + d.lost_a)
    assert found.model.length > 1 and found.model.word_probability([0] * 20) >= 0.95


def test_from_words_leaves_the_alphabet_alone():
    alphabet = np.array([[0.0, 1.0], [1.0, 0.0]])
    MemoryMarkovModel.from_words([[0, 1]], [1.0], alphabet)
    assert alphabet.flags.writeable


def test_support_is_the_complete_abstraction():
    signals = random_signals(np.random.default_rng(5), runs=4, n=30)
    for length in (1, 2, 3):
        model = memory_markov_model(signals, length)
        hist = history_abstraction(signals, length)
        ft = hist.system.finite_transitions()
        full = {
            (hist.strings[q], hist.strings[int(r)])
            for q in range(ft.n_states)
            if len(hist.strings[q]) == length and ft.enabled_mask[q, 0]
            for r in ft.successors(q, 0)
        }
        source, target, _ = model.edges()
        words = [tuple(w) for w in model.words.tolist()]
        assert {(words[q], words[r]) for q, r in zip(source, target)} == full


def test_two_dimensional_outputs_and_system():
    y = np.array([[0, 1], [0, 2], [0, 1], [3, 1], [0, 1], [0, 2]], float)
    model = memory_markov_model(Signal(y), 2)
    system = model.system()
    for q, w in enumerate(model.words):
        np.testing.assert_array_equal(system.output(q), model.alphabet[w[-1]])
    assert model.state_of([[0, 1], [0, 2]]) >= 0
    assert system.stochastic_transitions() is model.transitions


def test_always_probability():
    model = memory_markov_model(random_signals(np.random.default_rng(1), n=60), 2)
    good = np.array([True, True, False])
    for n in (2, 3, 5):
        expected = sum(p for w, p in behaviour(model, n).items() if 2.0 not in w)
        assert model.always_probability(good, n) == pytest.approx(expected)


def test_long_words_are_not_confused():
    # 4 symbols and memory 40: the words do not fit in one 64-bit number
    y = np.random.default_rng(0).integers(0, 4, 300)
    model = memory_markov_model(Signal(y), 40)
    assert model.n_states == 261
    np.testing.assert_array_equal(
        model.edge_words(), np.unique(np.lib.stride_tricks.sliding_window_view(y, 41), axis=0)
    )
    assert behaviour_distance(model, memory_markov_model(Signal(y), 39), 41).value == 0


# ---------------------------------------------------------------------- the distance


@pytest.mark.parametrize("seed", range(6))
def test_distance_against_enumeration(seed):
    rng = np.random.default_rng(seed)
    a = memory_markov_model(random_signals(rng), 1 + seed % 3)
    b = memory_markov_model(random_signals(rng), 1 + seed // 2)
    for n in range(max(a.length, b.length), 6):
        A, B = behaviour(a, n), behaviour(b, n)
        d = behaviour_distance(a, b, n)
        assert d.only_a == pytest.approx(sum(p for w, p in A.items() if w not in B), abs=1e-12)
        assert d.only_b == pytest.approx(sum(p for w, p in B.items() if w not in A), abs=1e-12)
        back = behaviour_distance(b, a, n)
        assert (back.only_a, back.only_b) == pytest.approx((d.only_b, d.only_a), abs=1e-12)


def test_distance_with_other_alphabets():
    a = memory_markov_model(Signal([0, 1, 0, 1, 0]), 1)
    b = memory_markov_model(Signal([5, 1, 5, 1, 5]), 2)
    d = behaviour_distance(a, b, 4)
    assert (d.only_a, d.only_b, float(d)) == (1, 1, 2)


def test_distance_is_not_a_metric():
    """R-0106, item 6: the triangle inequality fails."""

    def coin(p):  # the first output is 0 with probability p, then repeats
        words = np.array([[0, 0], [1, 1]])
        keep = np.array([p, 1 - p]) > 0
        return MemoryMarkovModel.from_words(words[keep], np.array([p, 1 - p])[keep], [0, 1])

    a, b, c = coin(1.0), coin(0.9), coin(0.0)
    ab, bc, ac = (behaviour_distance(x, y, 3).value for x, y in ((a, b), (b, c), (a, c)))
    assert (ab, bc, ac) == pytest.approx((0.1, 0.9, 2.0))


@pytest.mark.parametrize("seed", range(5))
def test_same_signals_nested(seed):
    """R-0106, items 2 and 3: from the same signals a longer memory gives no new word, and no
    observed first word is missing."""
    signals = random_signals(np.random.default_rng(seed), n=12)
    models = [memory_markov_model(signals, length) for length in (1, 2, 3, 4)]
    for short, long in itertools.combinations(models, 2):
        assert behaviour_distance(short, long, 6).only_b == 0
    for model, n in itertools.product(models, range(1, 13)):
        assert all(model.word_probability(s.outputs[:n]) > 0 for s in signals)


# ----------------------------------------------------------------------- the search


def test_choose_memory():
    signals = paper.simulate_rotation(np.random.default_rng(3), 400, 60)
    found = choose_memory(signals, 8, 0.0)
    # the arcs give 0 to memory 8 from memory 6 on and more than 0 before
    assert found.model.length == 6 and found.horizon == 8 and len(found.distances) == 6
    assert found.distances[-1] == 0 and min(found.distances[:-1]) > 0
    assert choose_memory(signals, 8, 2.0).model.length == 1


# --------------------------------------------------- statements of the source (R-0106)


def test_exact_model_reproduces_one_output_more_than_its_memory():
    """Item 1: a stationary signal, words of at most l + 1 outputs."""
    for length in (1, 3, 6):
        model = paper.rotation_model(length)
        for n in range(1, length + 2):
            words, p = paper.rotation_words(n)
            q = [model.word_probability(w) for w in words]
            np.testing.assert_allclose(q, p, atol=1e-12)
    words, p = paper.rotation_words(3)
    assert abs(paper.rotation_model(1).word_probability(words[0]) - p[0]) > 0.01


def test_proposition_6_fails_for_a_transient():
    """Item 4: the outputs are a b a a a ... for certain."""
    truth = MemoryMarkovModel.from_words([[0, 1]], [1.0], [0, 1])
    model = memory_markov_model(Signal([0, 1] + [0] * 98), 1)
    d = behaviour_distance(model, truth, 2)
    assert d.only_b == 0 and d.only_a == pytest.approx(97 / 98)
    # with words of exactly two outputs every window is a start, and the statement holds
    assert behaviour_distance(memory_markov_model(Signal([0, 1]), 1), truth, 2).value == 0


@pytest.mark.parametrize("length", [1, 2, 5, 9])
@pytest.mark.parametrize("extra", [2, 8])
def test_theorem_8_fails_for_two_copies(length, extra):
    """Item 8: the model starts in one copy and ends in the other, with probability 2^-l / 12."""
    n = length + extra  # outputs of a signal

    def step(x):
        return 2 * x if x <= 1 else 2.0 if x <= 2 else x - 3

    # starts between neighbouring break points have the same first n outputs
    ends = np.array([0.0] + [2.0**-k for k in range(n + 1, -1, -1)])
    pieces = [(ends[:-1] + s, ends[1:] + s) for s in (0, 3)] + [(np.array([1.0]), np.array([2.0]))]
    low, high = (np.concatenate(side) for side in zip(*pieces))
    words, starts, weights = [], [], []
    for x, size in zip((low + high) / 2, high - low):
        run = []
        for _ in range(n):
            run.append(0 if x <= 1 else 1 if x <= 2 else 2)  # b, a, d
            x = step(x)
        for copy in (run, [{0: 0, 1: 3, 2: 4}[y] for y in run]):  # b, c, e
            words.append(np.lib.stride_tricks.sliding_window_view(copy, length + 1))
            starts.append(copy[:length])
            weights.append(size)
    model = MemoryMarkovModel.from_words(
        np.concatenate(words),
        np.repeat(weights, n - length),
        range(5),
        initial_words=starts,
        initial_weights=weights,
    )
    p = model.word_probability([2] + [0] * length + [3])
    assert p == pytest.approx(2.0**-length / 12, rel=1e-9)


def test_close_neighbours_do_not_mean_close_to_the_system():
    """Item 7: memory 3 and 4 have the same words, but 9 % of the words of 20 outputs that
    memory 4 produces never occur."""
    models = {n: paper.rotation_model(n) for n in (3, 4, 20)}
    assert behaviour_distance(models[3], models[4], 20).value == 0
    assert behaviour_distance(models[4], models[20], 20).value == pytest.approx(0.089, abs=5e-4)


def test_figure_4():
    models = {n: paper.rotation_model(n) for n in range(3, 21)}
    blue = [behaviour_distance(models[n], models[20], 20).value for n in range(3, 20)]
    np.testing.assert_allclose(blue, paper.FIG4_BLUE, atol=1e-3)
    red = {n + 1: behaviour_distance(models[n], models[n + 1], 20).value for n in range(3, 20)}
    np.testing.assert_allclose(
        [red[n] for n in red], [paper.FIG4_RED.get(n, 0) for n in red], atol=1e-3
    )


def test_figure_5_small_sample():
    rng = np.random.default_rng(0)
    signals = paper.simulate_switched(rng, 20_000, 30)
    models = [memory_markov_model(signals, m) for m in (3, 4, 5)]
    steps = [behaviour_distance(x, y, 10).value for x, y in zip(models, models[1:])]
    np.testing.assert_allclose(steps, paper.FIG5_RED[:2], atol=0.02)


# --------------------------------------------------------------------------- refusals


def test_refusals():
    s = Signal([0, 1, 0, 1])
    with pytest.raises(ValueError, match="at least 5 outputs"):
        memory_markov_model(s, 4)
    with pytest.raises(ValueError, match="have inputs"):
        memory_markov_model(Signal([0, 1, 0], inputs=[0, 1]), 1)
    with pytest.raises(TypeError, match="Signal"):
        memory_markov_model([[0, 1]], 1)
    for bad in (0, 1.5, True):
        with pytest.raises(ValueError, match="length"):
            memory_markov_model(s, bad)
    model = memory_markov_model(s, 2)
    with pytest.raises(ValueError, match="n_outputs"):
        behaviour_distance(model, model, 1)
    with pytest.raises(ValueError, match="threshold"):
        choose_memory(s, 2, -1)
    with pytest.raises(ValueError, match="must differ"):
        MemoryMarkovModel.from_words([[0, 1]], [1.0], [0, 0])
    with pytest.raises(ValueError, match="symbol numbers"):
        MemoryMarkovModel.from_words([[0, 2]], [1.0], [0, 1])
    with pytest.raises(ValueError, match="one bool per symbol"):
        model.always_probability([True], 3)
