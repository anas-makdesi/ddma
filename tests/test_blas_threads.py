"""BLAS thread limits: in this process (comparison runs) and for worker processes."""

import os
import subprocess
import sys

import numpy as np
import pytest

import ddma.comparison as cmp
from ddma.threads import THREAD_VARIABLES, blas_threads, get_blas_threads, worker_threads

needs_blas = pytest.mark.skipif(
    not get_blas_threads(), reason="no BLAS that threadpoolctl can control is loaded"
)


@needs_blas
def test_blas_threads_limits_and_restores():
    before = get_blas_threads()
    with blas_threads(1):
        assert set(get_blas_threads().values()) == {1}
        a = np.random.default_rng(0).normal(size=(50, 50))
        np.linalg.eigvals(a)  # still works on one thread
    assert get_blas_threads() == before
    with blas_threads(None):
        assert get_blas_threads() == before


def test_blas_threads_rejects_zero():
    with pytest.raises(ValueError), blas_threads(0):
        pass


def test_worker_threads_sets_and_restores_the_environment(monkeypatch):
    monkeypatch.delenv("DDMA_WORKER_THREADS", raising=False)
    monkeypatch.setenv("OPENBLAS_NUM_THREADS", "7")
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    with worker_threads(1):
        assert all(os.environ[k] == "1" for k in THREAD_VARIABLES)
        # a process started here sees one thread
        out = subprocess.run(
            [sys.executable, "-c", "import os; print(os.environ['OPENBLAS_NUM_THREADS'])"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert out.stdout.strip() == "1"
    assert os.environ["OPENBLAS_NUM_THREADS"] == "7" and "OMP_NUM_THREADS" not in os.environ
    monkeypatch.setenv("DDMA_WORKER_THREADS", "3")
    with worker_threads(1):
        assert os.environ["MKL_NUM_THREADS"] == "3"
    monkeypatch.delenv("DDMA_WORKER_THREADS")
    with pytest.raises(ValueError), worker_threads(-1):
        pass


@needs_blas
def test_comparison_runs_use_one_blas_thread_by_default():
    seen = []

    @cmp.register("test.blas", task="model", replace_existing=True)
    def _(view, ctx):
        seen.append(set(get_blas_threads().values()))
        return cmp.Outcome(cmp.GuaranteeSummary("none"))

    try:
        b = cmp.Budget(n_data=10, n_test=10)
        assert cmp.run_method("test.blas", "scalar_map_thesis", b).status == "ok"
        own = get_blas_threads()
        b = cmp.Budget(n_data=10, n_test=10, options={"blas_threads": None})
        assert cmp.run_method("test.blas", "scalar_map_thesis", b).status == "ok"
        assert seen[0] == {1} and seen[1] == set(own.values())
    finally:
        cmp.unregister("test.blas")


def test_blas_threads_is_an_execution_option():
    from ddma.comparison._store import EXECUTION_OPTIONS

    assert "blas_threads" in EXECUTION_OPTIONS


def test_command_line_blas_threads(capsys):
    from ddma.comparison.__main__ import main

    argv = ["--benchmarks", "scalar_map_thesis", "--methods", "ddma.growth_map"]
    assert main([*argv, "--blas-threads", "2"]) == 0
    assert "Scores on" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main([*argv, "--blas-threads", "-1"])


def _pool_threads(_):
    from ddma.threads import get_blas_threads, get_num_threads

    return set(get_blas_threads().values()), get_num_threads(), os.environ["OMP_NUM_THREADS"]


@needs_blas
def test_init_worker_threads_limits_the_workers_only(monkeypatch):
    import concurrent.futures as cf
    import multiprocessing as mp

    from ddma.threads import init_worker_threads

    monkeypatch.delenv("DDMA_WORKER_THREADS", raising=False)
    before = dict(os.environ)
    with cf.ProcessPoolExecutor(
        1, mp_context=mp.get_context("spawn"), initializer=init_worker_threads, initargs=(1,)
    ) as pool:
        blas, omp, env = pool.submit(_pool_threads, 0).result()
    assert blas == {1} and omp == 1 and env == "1"
    assert dict(os.environ) == before


def test_bad_worker_thread_variable_is_named(monkeypatch):
    monkeypatch.setenv("DDMA_WORKER_THREADS", "auto")
    with pytest.raises(ValueError, match="DDMA_WORKER_THREADS"), worker_threads(1):
        pass
