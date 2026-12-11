"""Number of threads used by ddma's compiled kernels.

The kernels that learn models from data (the monotone maps of ``PartitionedSimulatingMap``
and ``BoundedDerivativeModel``, and the growth cones of ``GrowthMap`` and the growth
methods) and the one that builds ``SymbolicAbstraction`` run on several threads when the
compiled kernel was built with OpenMP.

Results are **bit-identical for any number of threads**: the learning kernels only keep
minima and maxima of the data, which do not depend on the order in which threads write
them, and every running min/max along the grid is computed by one thread in a fixed order;
in the abstraction every state-input pair is computed on its own.

By default the kernels use OpenMP's default: the value of the environment variable
``OMP_NUM_THREADS`` if it is set, otherwise all cores.

>>> from ddma.threads import set_num_threads, get_num_threads
>>> set_num_threads(4)      # use 4 threads
>>> set_num_threads(None)   # back to the default

The linear-algebra library under NumPy and SciPy (BLAS: OpenBLAS, MKL, ...) has its own
threads. By default it uses all cores, which makes the small matrices of ddma slower, not
faster, and much slower when several processes run at once (measured: a balanced
truncation run took 11 s with all 4 cores and 4.6 s with one BLAS thread). Unlike ddma's
kernels, BLAS can round differently with another number of threads (last digits only).
:func:`blas_threads` limits it inside a ``with`` block; :func:`init_worker_threads`
(initializer of a process pool) and :func:`worker_threads` (environment for processes
started inside a ``with`` block) give worker processes one thread each. ddma's comparison runs every
method with one BLAS thread, and its worker processes use one thread for everything.

>>> from ddma.threads import blas_threads
>>> with blas_threads(1):   # NumPy/SciPy linear algebra on one thread here
...     pass
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator

from .methods.partitioned import _core

__all__ = [
    "set_num_threads",
    "get_num_threads",
    "openmp_available",
    "blas_threads",
    "get_blas_threads",
    "worker_threads",
    "init_worker_threads",
    "THREAD_VARIABLES",
]

#: environment variables that set the size of a new process's thread pools: OpenMP (ddma's
#: kernels and some BLAS), OpenBLAS, MKL, Apple Accelerate (vecLib) and BLIS. They are read
#: once, when the library is loaded, so they only act on processes started after they are set.
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)


def set_num_threads(n: int | None = None) -> None:
    """Use ``n`` threads in the compiled kernels (``None`` or 0: OpenMP's default).

    Has no effect when the compiled kernel is not installed or was built without OpenMP
    (then everything runs on one thread, with the same results).
    """
    if n is None:
        n = 0
    n = int(n)
    if n < 0:
        raise ValueError("number of threads must be >= 0")
    if _core is not None:
        _core.set_num_threads(n)


def get_num_threads() -> int:
    """Number of threads the compiled kernels will use (1 without OpenMP)."""
    return int(_core.get_num_threads()) if _core is not None else 1


def openmp_available() -> bool:
    """Whether the compiled kernel was built with OpenMP (threads)."""
    return bool(_core is not None and _core.openmp_available())


def _check_count(n) -> int:
    n = int(n)
    if n < 1:
        raise ValueError(f"number of threads must be >= 1, not {n}")
    return n


@contextlib.contextmanager
def blas_threads(n: int | None = 1) -> Iterator[None]:
    """Limit the BLAS libraries loaded in this process to ``n`` threads in a ``with`` block.

    ``None``: leave them as they are. Acts on every BLAS that ``threadpoolctl`` can control
    (OpenBLAS, MKL, BLIS, FlexiBLAS); Apple Accelerate cannot be changed at run time (set
    ``VECLIB_MAXIMUM_THREADS`` before Python starts). ddma's own kernels are not affected
    (see :func:`set_num_threads`). Blocks can be nested; the previous limits come back at
    the end of each block. Not thread-safe: the limits are global to the process, so use
    it from one Python thread at a time (the same holds for :func:`worker_threads`).
    """
    if n is None:
        yield
        return
    n = _check_count(n)
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=n, user_api="blas"):
        yield


def get_blas_threads() -> dict[str, int]:
    """Threads of each BLAS library loaded in this process, by library (e.g. ``openblas``).

    Empty when no library that ``threadpoolctl`` can see is loaded.
    """
    from threadpoolctl import threadpool_info

    return {
        f"{d['internal_api']}:{os.path.basename(d['filepath'])}": int(d["num_threads"])
        for d in threadpool_info()
        if d.get("user_api") == "blas"
    }


def _worker_count(n):
    """``n``, or the value of ``DDMA_WORKER_THREADS`` when that is set (checked)."""
    override = os.environ.get("DDMA_WORKER_THREADS")
    if override:
        try:
            return _check_count(override)
        except ValueError:
            raise ValueError(
                f"DDMA_WORKER_THREADS must be a whole number >= 1, not {override!r}"
            ) from None
    return None if n is None else _check_count(n)


#: limits set by :func:`init_worker_threads`, kept alive for the life of the worker
_worker_limits = []


def init_worker_threads(n: int | None = 1) -> None:
    """Initializer of a worker process: ``n`` threads in all its pools from now on.

    Pass it as ``initializer`` (with ``initargs=(n,)``) of a ``ProcessPoolExecutor`` or
    ``multiprocessing.Pool``: it limits every BLAS and OpenMP pool that ``threadpoolctl``
    can control in the worker (so also ddma's kernels) and sets :data:`THREAD_VARIABLES`
    for the worker's own children, without touching the parent process. ``None``: no
    change. ``DDMA_WORKER_THREADS``, if set, replaces ``n``. With ``w`` workers on ``c``
    cores, pools of all cores would run ``w c`` threads at once and slow everything down.
    """
    n = _worker_count(n)
    if n is None:
        return
    from threadpoolctl import threadpool_limits

    for k in THREAD_VARIABLES:
        os.environ[k] = str(n)
    set_num_threads(n)
    _worker_limits.append(threadpool_limits(limits=n))


@contextlib.contextmanager
def worker_threads(n: int | None = 1) -> Iterator[None]:
    """Give each process started inside the ``with`` block ``n`` threads in all its pools.

    Sets :data:`THREAD_VARIABLES` (OpenMP, so also ddma's kernels, and every BLAS) to ``n``
    while the block runs and restores them after. Libraries that this process loads inside
    the block also read them, so prefer :func:`init_worker_threads` as the initializer of a
    process pool when the block runs other code.
    Use it around a pool of worker processes: with ``w`` workers on ``c`` cores, pools of
    all cores would run ``w c`` threads at once and slow everything down. ``None``: leave
    the variables as they are. The environment variable ``DDMA_WORKER_THREADS``, if set,
    replaces ``n`` (e.g. to give large problems more threads per worker).
    """
    n = _worker_count(n)
    if n is None:
        yield
        return
    value = str(n)
    saved = {k: os.environ.get(k) for k in THREAD_VARIABLES}
    try:
        for k in THREAD_VARIABLES:
            os.environ[k] = value
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
