"""The compiled point bounds of ddma.jacobian_image give bit-identical boxes to NumPy."""

import numpy as np
import pytest

from ddma import jacobian_image
from ddma.jacobian_image import JacobianBoundImage

HAS_KERNEL = jacobian_image._core is not None and hasattr(jacobian_image._core, "cone_bounds")
needs_kernel = pytest.mark.skipif(not HAS_KERNEL, reason="compiled kernel not built")


def _map(n, n_u, rng):
    M = rng.normal(size=(n, n))
    G = rng.normal(size=(n, n_u))

    def f(x, u):
        return np.sin(x @ M.T) + x**2 * 0.1 + u @ G.T

    # crude but valid Jacobian bounds on [-2, 2]^n x [-1, 1]^n_u
    A_hi = np.abs(M) + 0.4 * np.eye(n)
    B = np.abs(G) + 1e-3
    return f, -A_hi, A_hi, G - 1e-3, G + 1e-3, B


def _boxes(n, k, rng):
    lo = rng.uniform(-2, 1.5, size=(k, n))
    hi = lo + rng.uniform(0, 0.5, size=(k, n)) * (rng.uniform(size=(k, n)) > 0.1)
    return lo, hi


@needs_kernel
@pytest.mark.parametrize("r", [1, 2, 3, 4])
@pytest.mark.parametrize("n,n_u", [(1, 1), (2, 1), (3, 2), (5, 4)])  # d = 9: pairwise sums
def test_backends_identical(r, n, n_u):
    rng = np.random.default_rng(100 * r + 10 * n + n_u)
    f, A_lo, A_hi, B_lo, B_hi, _ = _map(n, n_u, rng)
    lo, hi = _boxes(n, 40, rng)
    u = rng.uniform(-1, 0.5, size=(40, n_u))
    u_hi = u + rng.uniform(0, 0.5, size=(40, n_u))
    kw = dict(points_per_axis=r, w_lo=-0.01, w_hi=0.02)
    for final in ("vertices", "lp") if r <= 2 else ("vertices",):
        if final == "lp":
            pytest.importorskip("scipy")
        a = JacobianBoundImage(f, A_lo, A_hi, B_lo, B_hi, final=final, backend="cpp", **kw)
        b = JacobianBoundImage(f, A_lo, A_hi, B_lo, B_hi, final=final, backend="numpy", **kw)
        for args in ((lo, hi, u), (lo, hi, u, u_hi), (lo, hi, u[:1])):
            ya, yb = a.box_image(*args), b.box_image(*args)
            for p, q in zip(ya, yb):
                assert p.shape == q.shape
                assert np.array_equal(p, q)
        assert a.n_evaluations == b.n_evaluations


@needs_kernel
def test_threads_do_not_change_the_bounds():
    from ddma import _core

    rng = np.random.default_rng(7)
    f, A_lo, A_hi, *_ = _map(3, 1, rng)
    lo, hi = _boxes(3, 3000, rng)
    img = JacobianBoundImage(f, A_lo, A_hi, backend="cpp")
    old = _core.get_num_threads()
    try:
        _core.set_num_threads(1)
        one = img.box_image(lo, hi, np.zeros((1, 1)))
        _core.set_num_threads(4)
        four = img.box_image(lo, hi, np.zeros((1, 1)))
    finally:
        _core.set_num_threads(old)
    for p, q in zip(one, four):
        assert np.array_equal(p, q)


def test_backend_option():
    f = lambda x, u: x  # noqa: E731
    with pytest.raises(ValueError):
        JacobianBoundImage(f, [[1.0]], [[1.0]], backend="gpu")
    img = JacobianBoundImage(f, [[1.0]], [[1.0]], backend="numpy")
    lo, hi = img.box_image([[0.0]], [[1.0]], [[0.0]])
    assert lo[0, 0] <= 0.0 and hi[0, 0] >= 1.0


def test_cpp_backend_needs_the_kernel(monkeypatch):
    monkeypatch.setattr(jacobian_image, "_core", None)
    img = JacobianBoundImage(lambda x, u: x, [[1.0]], [[1.0]], backend="cpp")
    with pytest.raises(RuntimeError):
        img.box_image([[0.0]], [[1.0]], [[0.0]])
