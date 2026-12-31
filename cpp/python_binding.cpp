// pybind11 module ddma._core: compiled kernels (optional; ddma falls back to NumPy).
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "ddma_abstraction.hpp"
#include "ddma_clusters.hpp"
#include "ddma_cones.hpp"
#include "ddma_core.hpp"
#include "ddma_diagrams.hpp"
#include "ddma_games.hpp"
#include "ddma_growth.hpp"
#include "ddma_monitor.hpp"
#include "ddma_product.hpp"
#include "ddma_scaling.hpp"
#include "ddma_small_lp.hpp"
#include "ddma_box_noise.hpp"
#include "ddma_stochastic.hpp"
#include "ddma_transport.hpp"
#include "ddma_synthesis.hpp"

#include <algorithm>
#include <chrono>
#include <limits>
#include <type_traits>

namespace py = pybind11;
using arr = py::array_t<double, py::array::c_style | py::array::forcecast>;
using arr8 = py::array_t<std::int8_t, py::array::c_style | py::array::forcecast>;

template <class T>
static py::tuple fit_sigma_t(arr Z, arr Y, std::vector<arr> edges, arr theta, arr8 signs) {
  if (Z.ndim() != 2 || Y.ndim() != 2 || Z.shape(0) != Y.shape(0))
    throw std::invalid_argument("Z must be (K, n) and Y (K, m)");
  const auto K = Z.shape(0), n = Z.shape(1), m = Y.shape(1);
  if (std::ptrdiff_t(edges.size()) != n) throw std::invalid_argument("one edge array per input");
  std::vector<const double*> e;
  std::vector<std::ptrdiff_t> ne, shape;
  for (auto& a : edges) {
    e.push_back(a.data());
    ne.push_back(a.size());
    shape.push_back(a.size() - 1);
  }
  shape.push_back(m);
  py::array_t<T> lower(shape), upper(shape);
  {
    py::gil_scoped_release release;
    ddma::fit_sigma<T>(Z.data(), Y.data(), K, n, m, e, ne, theta.data(), signs.data(),
                       lower.mutable_data(), upper.mutable_data());
  }
  return py::make_tuple(lower, upper);
}

static py::tuple fit_sigma(arr Z, arr Y, std::vector<arr> edges, arr theta, arr8 signs,
                           bool single) {
  return single ? fit_sigma_t<float>(Z, Y, edges, theta, signs)
                : fit_sigma_t<double>(Z, Y, edges, theta, signs);
}

// ---------------------------------------------------------------- growth cones
using arri64 = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;

// Point bounds of the Jacobian image (ddma.jacobian_image): z_lo, z_hi (k, d), fracs
// (T, d), fvals (M, m), row (T, k), pos_hi, neg_lo (m, d). Returns (lower, upper) (k, m).
static py::tuple cone_bounds(arr z_lo, arr z_hi, arr fracs, arr fvals, arri64 row, arr pos_hi,
                             arr neg_lo) {
  if (z_lo.ndim() != 2 || z_hi.ndim() != 2 || fracs.ndim() != 2 || fvals.ndim() != 2 ||
      row.ndim() != 2 || pos_hi.ndim() != 2 || neg_lo.ndim() != 2)
    throw std::invalid_argument("all arrays must be two-dimensional");
  const auto k = z_lo.shape(0), d = z_lo.shape(1), T = fracs.shape(0), M = fvals.shape(0),
             m = fvals.shape(1);
  if (z_hi.shape(0) != k || z_hi.shape(1) != d || fracs.shape(1) != d || row.shape(0) != T ||
      row.shape(1) != k || pos_hi.shape(0) != m || pos_hi.shape(1) != d ||
      neg_lo.shape(0) != m || neg_lo.shape(1) != d)
    throw std::invalid_argument("array shapes do not match");
  const std::int64_t* r = row.data();
  for (std::ptrdiff_t q = 0; q < T * k; ++q)
    if (r[q] < 0 || r[q] >= M) throw std::invalid_argument("row index out of range");
  py::array_t<double> lower({k, m}), upper({k, m});
  {
    py::gil_scoped_release release;
    ddma::cone_bounds(z_lo.data(), z_hi.data(), k, int(d), fracs.data(), T, fvals.data(),
                      int(m), r, pos_hi.data(), neg_lo.data(), lower.mutable_data(),
                      upper.mutable_data());
  }
  return py::make_tuple(lower, upper);
}

// ---------------------------------------------------------------- small LPs
// A (P, n) >= 0, B (P, R): the covering programs min 1.theta, A theta >= B[:, r],
// 0 <= theta <= T. Returns (theta (R, n), status (R,)).
static py::tuple small_lp_rows(arr A, arr B, double T, bool bland) {
  if (A.ndim() != 2 || B.ndim() != 2 || A.shape(0) != B.shape(0))
    throw std::invalid_argument("A must be (P, n) and B (P, R)");
  const auto P = A.shape(0), n = A.shape(1), R = B.shape(1);
  if (n < 1) throw std::invalid_argument("A needs at least one column");
  py::array_t<double> theta({R, n});
  py::array_t<std::int64_t> status(R);
  {
    py::gil_scoped_release release;
    ddma::small_lp_rows(A.data(), B.data(), P, int(n), R, T, bland, theta.mutable_data(),
                        status.mutable_data());
  }
  return py::make_tuple(theta, status);
}

// ---------------------------------------------------------------- synthesis
// first/last: (nq, np, n) C-order arrays of uint8/uint16/int32; enabled: (nq, np) uint8.
using arru8 = py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>;
using shape_t = std::vector<std::ptrdiff_t>;

template <class T>
static ddma::PairBoxes<T> view(const py::array& first, const py::array& last, const arru8& en) {
  if (first.ndim() != 3 || last.ndim() != 3 || en.ndim() != 2)
    throw std::invalid_argument("first/last must be (nq, np, n) and enabled (nq, np)");
  for (int d = 0; d < 3; ++d)
    if (first.shape(d) != last.shape(d)) throw std::invalid_argument("first/last shapes differ");
  if (en.shape(0) != first.shape(0) || en.shape(1) != first.shape(1))
    throw std::invalid_argument("enabled must be (nq, np)");
  const auto nq = first.shape(0), np_ = first.shape(1), n = first.shape(2);
  ddma::PairBoxes<T> a{static_cast<const T*>(first.data()), static_cast<const T*>(last.data()),
                       en.data(), nq, np_, n, np_ * n, n, 1, np_, 1, {}};
  for (std::ptrdiff_t j = 0; j < n; ++j) a.dim.push_back(j);
  return a;
}

template <class T, class F>
static auto with_type(py::array first, py::array last, F f) {
  using A = py::array_t<T, py::array::c_style | py::array::forcecast>;
  A fa = A::ensure(first), la = A::ensure(last);
  return f(fa, la);
}

template <class F>
static auto dispatch(py::array first, py::array last, F f) {
  const char k = first.dtype().kind();
  const auto sz = first.dtype().itemsize();
  if (k == 'u' && sz == 1) return with_type<std::uint8_t>(first, last, f);
  if (k == 'u' && sz == 2) return with_type<std::uint16_t>(first, last, f);
  return with_type<std::int32_t>(first, last, f);
}

static py::array_t<std::uint8_t> box_all_in(py::array first, py::array last, arru8 en,
                                            shape_t shape, arru8 W) {
  py::array_t<std::uint8_t> good({en.shape(0), en.shape(1)});
  dispatch(first, last, [&](auto& fa, auto& la) {
    using T = typename std::remove_reference_t<decltype(fa)>::value_type;
    auto a = view<T>(fa, la, en);
    if (W.size() != a.nq) throw std::invalid_argument("W must have one entry per state");
    py::gil_scoped_release release;
    ddma::box_all_in<T>(a, shape, W.data(), good.mutable_data());
    return 0;
  });
  return good;
}

static py::tuple safety(py::array first, py::array last, arru8 en, shape_t shape, arru8 safe,
                        py::object fixed_obj) {
  py::array_t<std::uint8_t> W(safe.size()), allowed({en.shape(0), en.shape(1)});
  arru8 fixed;
  const std::uint8_t* fixed_ptr = nullptr;
  if (!fixed_obj.is_none()) {
    fixed = fixed_obj.cast<arru8>();
    if (fixed.size() != safe.size()) throw std::invalid_argument("fixed must match safe");
    fixed_ptr = fixed.data();
  }
  std::copy(safe.data(), safe.data() + safe.size(), W.mutable_data());
  std::ptrdiff_t rounds = dispatch(first, last, [&](auto& fa, auto& la) {
    using T = typename std::remove_reference_t<decltype(fa)>::value_type;
    auto a = view<T>(fa, la, en);
    if (safe.size() != a.nq) throw std::invalid_argument("safe must have one entry per state");
    py::gil_scoped_release release;
    return ddma::safety<T>(a, shape, W.mutable_data(), allowed.mutable_data(), 100000,
                           fixed_ptr);
  });
  return py::make_tuple(W, allowed, rounds);
}

static py::tuple reach_avoid(py::array first, py::array last, arru8 en, shape_t shape,
                             arru8 target, arru8 avoid) {
  const auto nq = en.shape(0);
  py::array_t<std::uint8_t> R(nq), allowed({en.shape(0), en.shape(1)});
  py::array_t<double> value(nq);
  std::ptrdiff_t rounds = dispatch(first, last, [&](auto& fa, auto& la) {
    using T = typename std::remove_reference_t<decltype(fa)>::value_type;
    auto a = view<T>(fa, la, en);
    if (target.size() != nq || avoid.size() != nq)
      throw std::invalid_argument("target/avoid must have one entry per state");
    py::gil_scoped_release release;
    return ddma::reach_avoid<T>(a, shape, target.data(), avoid.data(), R.mutable_data(),
                                value.mutable_data(), allowed.mutable_data());
  });
  return py::make_tuple(R, value, allowed, rounds);
}


// Successor cells of every pair (q, p) of a box abstraction, sorted: (ptr, idx) with the
// cells of pair q*np+p in idx[ptr[q*np+p]:ptr[q*np+p+1]] (empty for disabled pairs). With
// parts (nq, np, L, n) the row is the union of the L part boxes (as
// GridAbstraction.successor_cells), else the box [first, last].
template <class T>
static void box_enum(const T* f, const T* l, std::ptrdiff_t nd, const std::vector<std::int64_t>& stride,
                     const shape_t& shape, std::vector<std::int64_t>& out) {
  std::int64_t total = 1, base = 0;
  for (std::ptrdiff_t j = 0; j < nd; ++j) {
    if (l[j] < f[j]) return;  // empty box
    if (std::int64_t(f[j]) < 0 || std::int64_t(l[j]) >= shape[j])
      throw std::invalid_argument("successor box outside the grid");
    total *= std::int64_t(l[j]) - f[j] + 1;
    base += std::int64_t(f[j]) * stride[j];
  }
  std::vector<std::int64_t> cur(f, f + nd);
  for (std::int64_t c = 0; c < total; ++c) {
    out.push_back(base);
    for (std::ptrdiff_t j = nd - 1; j >= 0; --j) {  // odometer, last axis fastest (C order)
      if (cur[j] < l[j]) {
        ++cur[j];
        base += stride[j];
        break;
      }
      base -= (cur[j] - f[j]) * stride[j];
      cur[j] = f[j];
    }
  }
}

static py::tuple box_cells(py::array first, py::array last, arru8 en, shape_t shape,
                           py::object parts_first, py::object parts_last) {
  const bool parts = !parts_first.is_none();
  py::array src_f = parts ? parts_first.cast<py::array>() : first;
  py::array src_l = parts ? parts_last.cast<py::array>() : last;
  return dispatch(src_f, src_l, [&](auto& fa, auto& la) {
    using T = typename std::remove_reference_t<decltype(fa)>::value_type;
    if (en.ndim() != 2) throw std::invalid_argument("enabled must be (nq, np)");
    const std::ptrdiff_t nq = en.shape(0), np_ = en.shape(1);
    const std::ptrdiff_t nd = std::ptrdiff_t(shape.size());
    const int k = parts ? 4 : 3;
    bool ok = fa.ndim() == k && la.ndim() == k;
    for (int j = 0; ok && j < k; ++j) ok = fa.shape(j) == la.shape(j);
    ok = ok && fa.shape(0) == nq && fa.shape(1) == np_ && fa.shape(k - 1) == nd;
    if (!ok) throw std::invalid_argument("boxes must be (nq, np, n) or parts (nq, np, L, n)");
    const std::ptrdiff_t L = parts ? fa.shape(2) : 1;
    std::vector<std::int64_t> stride(nd, 1);
    for (std::ptrdiff_t j = nd - 2; j >= 0; --j) stride[j] = stride[j + 1] * shape[j + 1];
    const T* F = fa.data();
    const T* Lst = la.data();
    const std::uint8_t* E = en.data();
    std::vector<std::int64_t> ptr(nq * np_ + 1, 0), idx, row;
    {
      py::gil_scoped_release release;
      for (std::ptrdiff_t r = 0; r < nq * np_; ++r) {
        if (E[r]) {
          row.clear();
          for (std::ptrdiff_t k = 0; k < L; ++k)
            box_enum<T>(F + (r * L + k) * nd, Lst + (r * L + k) * nd, nd, stride, shape, row);
          if (L > 1) {
            std::sort(row.begin(), row.end());
            row.erase(std::unique(row.begin(), row.end()), row.end());
          }
          idx.insert(idx.end(), row.begin(), row.end());
        }
        ptr[r + 1] = std::int64_t(idx.size());
      }
    }
    return py::make_tuple(py::array_t<std::int64_t>(ptr.size(), ptr.data()),
                          py::array_t<std::int64_t>(idx.size(), idx.data()));
  });
}

// ---------------------------------------------------------------- growth cones
struct GridArgs {
  std::vector<const double*> e;
  std::vector<std::ptrdiff_t> ne;
};

static GridArgs grid_args(const arr& Z, const arr& y, const std::vector<arr>& edges,
                          const arr& gl, const arr& gh) {
  if (Z.ndim() != 2 || y.ndim() != 1 || Z.shape(0) != y.shape(0))
    throw std::invalid_argument("Z must be (K, n) and y (K,)");
  const auto n = Z.shape(1);
  if (std::ptrdiff_t(edges.size()) != n || gl.size() != n || gh.size() != n)
    throw std::invalid_argument("one edge array and one derivative bound per input");
  GridArgs g;
  for (auto& a : edges) {
    g.e.push_back(a.data());
    g.ne.push_back(a.size());
  }
  return g;
}

static py::tuple growth_vertices(arr Z, arr y, std::vector<arr> edges, arr gl, arr gh,
                                 double theta) {
  auto g = grid_args(Z, y, edges, gl, gh);
  py::array_t<double> lo(g.ne), up(g.ne);
  {
    py::gil_scoped_release release;
    ddma::growth_vertices(Z.data(), y.data(), Z.shape(0), Z.shape(1), g.e, g.ne, gl.data(),
                          gh.data(), theta, lo.mutable_data(), up.mutable_data());
  }
  return py::make_tuple(lo, up);
}

static py::tuple growth_local(arr Z, arr y, std::vector<arr> edges, arr gl, arr gh,
                              double theta, bool slab) {
  auto g = grid_args(Z, y, edges, gl, gh);
  std::vector<std::ptrdiff_t> shape;
  for (auto s : g.ne) shape.push_back(s - 1);
  py::array_t<double> lo(shape), up(shape);
  {
    py::gil_scoped_release release;
    ddma::growth_local(Z.data(), y.data(), Z.shape(0), Z.shape(1), g.e, g.ne, gl.data(),
                       gh.data(), theta, slab, lo.mutable_data(), up.mutable_data());
  }
  return py::make_tuple(lo, up);
}

// ---------------------------------------------------------------- abstraction
// The spec is a dict built by ddma.abstraction (see ddma_abstraction.hpp):
//   mode, n, nq, np, edges, gathers [(offq, offp, lo, hi, outs, target)], gm, gp, g
//   (each None or (qmid, qrad, pmid | None, prad | None)), g_lo, g_hi, box_lo, box_hi
//   (None or per-pair arrays), assumption (None or (a_lo, a_hi, c_lo, c_hi)).
using arri64 = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;

namespace {
struct AbsHolder {
  ddma::AbsSpec s;
  std::vector<py::object> keep;  // arrays the spec points into
};
}  // namespace

static const double* keep_double(AbsHolder& h, py::handle o) {
  arr a = arr::ensure(o);
  if (!a) throw std::invalid_argument("expected a float array");
  h.keep.push_back(a);
  return a.data();
}

static ddma::AbsAffine affine_spec(AbsHolder& h, py::handle o) {
  ddma::AbsAffine a;
  if (o.is_none()) return a;
  auto t = o.cast<py::tuple>();
  a.qmid = keep_double(h, t[0]);
  a.qrad = keep_double(h, t[1]);
  if (!t[2].is_none()) {
    a.pmid = keep_double(h, t[2]);
    a.prad = keep_double(h, t[3]);
  }
  return a;
}

static void abs_spec(AbsHolder& h, const py::dict& d) {
  auto& s = h.s;
  s.mode = d["mode"].cast<int>();
  s.n = d["n"].cast<int>();
  s.nq = d["nq"].cast<std::ptrdiff_t>();
  s.np = d["np"].cast<std::ptrdiff_t>();
  for (auto e : d["edges"].cast<py::list>()) {
    s.edges.push_back(keep_double(h, e));
    s.ne.push_back(py::len(e));
  }
  if (std::ptrdiff_t(s.edges.size()) != s.n) throw std::invalid_argument("one edge array per state");
  for (auto item : d["gathers"].cast<py::list>()) {
    auto t = item.cast<py::tuple>();
    ddma::AbsGather g;
    arri64 oq = arri64::ensure(t[0]), op = arri64::ensure(t[1]);
    if (oq.size() != s.nq || op.size() != s.np)
      throw std::invalid_argument("offsets must have one entry per state / input cell");
    h.keep.push_back(oq);
    h.keep.push_back(op);
    g.offq = oq.data();
    g.offp = op.data();
    for (int k = 2; k <= 3; ++k) {
      py::array a = py::array::ensure(t[k], py::array::c_style);
      const char kind = a.dtype().kind();
      const auto sz = a.dtype().itemsize();
      if (kind != 'f' || (sz != 4 && sz != 8)) throw std::invalid_argument("bounds must be float32/64");
      if (k == 3 && (sz == 4) != g.f32) throw std::invalid_argument("lower/upper dtypes differ");
      g.f32 = sz == 4;
      h.keep.push_back(a);
      (k == 2 ? g.lo : g.hi) = a.data();
    }
    g.outs = t[4].cast<std::vector<int>>();
    g.m = int(g.outs.size());
    g.target = t[5].cast<int>();
    for (int o : g.outs)
      if (o < 0 || o >= s.n) throw std::invalid_argument("output index out of range");
    s.gathers.push_back(std::move(g));
  }
  s.gm = affine_spec(h, d["gm"]);
  s.gp = affine_spec(h, d["gp"]);
  s.g = affine_spec(h, d["g"]);
  if (!d["g_lo"].is_none()) {
    s.g_lo = keep_double(h, d["g_lo"]);
    s.g_hi = keep_double(h, d["g_hi"]);
  }
  if (!d["box_lo"].is_none()) {
    s.box_lo = keep_double(h, d["box_lo"]);
    s.box_hi = keep_double(h, d["box_hi"]);
  }
  if (s.mode == 1 && !(s.gm.set() && s.gp.set())) throw std::invalid_argument("model needs gm, gp");
  if (s.mode == 2 && !s.box_lo) throw std::invalid_argument("mode 2 needs box_lo, box_hi");
  if (!d["assumption"].is_none()) {
    auto t = d["assumption"].cast<py::tuple>();
    s.assume = true;
    s.a_lo = t[0].cast<std::vector<double>>();
    s.a_hi = t[1].cast<std::vector<double>>();
    s.c_lo = t[2].cast<std::vector<std::ptrdiff_t>>();
    s.c_hi = t[3].cast<std::vector<std::ptrdiff_t>>();
  }
  for (auto k : s.ne)
    if (k < 2) throw std::invalid_argument("every axis needs at least one cell");
  s.prepare();
}

// Fill the rows qs of enabled (nq, np) and first/last (nq, np, n) in place.
static void abstraction_rows(py::dict spec, arri64 qs, py::array enabled, py::array first,
                             py::array last) {
  AbsHolder h;
  abs_spec(h, spec);
  const auto& s = h.s;
  auto check = [&](const py::array& a, int nd) {
    if (!(a.flags() & py::array::c_style) || !a.writeable() || a.ndim() != nd ||
        a.shape(0) != s.nq || a.shape(1) != s.np || (nd == 3 && a.shape(2) != s.n))
      throw std::invalid_argument("outputs must be writeable C-ordered (nq, np[, n]) arrays");
  };
  check(enabled, 2);
  check(first, 3);
  check(last, 3);
  if (enabled.dtype().itemsize() != 1) throw std::invalid_argument("enabled must be bool");
  if (!first.dtype().is(last.dtype())) throw std::invalid_argument("first/last dtypes differ");
  for (std::ptrdiff_t i = 0; i < qs.size(); ++i)
    if (qs.data()[i] < 0 || qs.data()[i] >= s.nq) throw std::invalid_argument("state index out of range");
  if (s.g_lo && std::ptrdiff_t(py::len(spec["g_lo"])) != qs.size() * s.np)
    throw std::invalid_argument("g_lo must have one row per pair");
  if (s.box_lo && std::ptrdiff_t(py::len(spec["box_lo"])) != qs.size() * s.np)
    throw std::invalid_argument("box_lo must have one row per pair");
  auto* en = static_cast<std::uint8_t*>(enabled.mutable_data());
  const char k = first.dtype().kind();
  const auto sz = first.dtype().itemsize();
  py::gil_scoped_release release;
  if (k == 'u' && sz == 1)
    ddma::abstraction_rows(s, qs.data(), qs.size(), en, static_cast<std::uint8_t*>(first.mutable_data()),
                           static_cast<std::uint8_t*>(last.mutable_data()));
  else if (k == 'u' && sz == 2)
    ddma::abstraction_rows(s, qs.data(), qs.size(), en, static_cast<std::uint16_t*>(first.mutable_data()),
                           static_cast<std::uint16_t*>(last.mutable_data()));
  else if (k == 'i' && sz == 4)
    ddma::abstraction_rows(s, qs.data(), qs.size(), en, static_cast<std::int32_t*>(first.mutable_data()),
                           static_cast<std::int32_t*>(last.mutable_data()));
  else
    throw std::invalid_argument("first/last must be uint8, uint16 or int32");
}

// Transitions of the pairs (Q[k], P[k]): (enabled (k,) bool, first, last (k, n) of dtype).
static py::tuple abstraction_pairs(py::dict spec, arri64 Q, arri64 P, py::dtype dtype) {
  AbsHolder h;
  abs_spec(h, spec);
  const auto& s = h.s;
  const auto k = Q.size();
  if (P.size() != k) throw std::invalid_argument("Q and P must have the same length");
  for (std::ptrdiff_t i = 0; i < k; ++i)
    if (Q.data()[i] < 0 || Q.data()[i] >= s.nq || P.data()[i] < 0 || P.data()[i] >= s.np)
      throw std::invalid_argument("cell index out of range");
  if (s.g_lo && std::ptrdiff_t(py::len(spec["g_lo"])) != k) throw std::invalid_argument("g_lo must have one row per pair");
  if (s.box_lo && std::ptrdiff_t(py::len(spec["box_lo"])) != k) throw std::invalid_argument("box_lo must have one row per pair");
  py::array_t<bool> en(k);
  py::array first(dtype, std::vector<std::ptrdiff_t>{k, s.n}), last(dtype, std::vector<std::ptrdiff_t>{k, s.n});
  auto* e = reinterpret_cast<std::uint8_t*>(en.mutable_data());
  const char kd = dtype.kind();
  const auto sz = dtype.itemsize();
  {
    py::gil_scoped_release release;
    if (kd == 'u' && sz == 1)
      ddma::abstraction_pairs(s, Q.data(), P.data(), k, e, static_cast<std::uint8_t*>(first.mutable_data()),
                              static_cast<std::uint8_t*>(last.mutable_data()));
    else if (kd == 'u' && sz == 2)
      ddma::abstraction_pairs(s, Q.data(), P.data(), k, e, static_cast<std::uint16_t*>(first.mutable_data()),
                              static_cast<std::uint16_t*>(last.mutable_data()));
    else if (kd == 'i' && sz == 4)
      ddma::abstraction_pairs(s, Q.data(), P.data(), k, e, static_cast<std::int32_t*>(first.mutable_data()),
                              static_cast<std::int32_t*>(last.mutable_data()));
    else
      throw std::invalid_argument("dtype must be uint8, uint16 or int32");
  }
  return py::make_tuple(en, first, last);
}

// ---------------------------------------------------------------- assumption monitor
// Shared arguments: lo, hi (m, n) slope bounds; theta (m,); tol; Z (K, n), Y (K, m).
using arri64m = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;
using arru8m = py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>;

struct MonArgs {
  ddma::mon::Spec s;
  ddma::mon::View v;
};

static MonArgs mon_args(const arr& lo, const arr& hi, const arr& theta, double tol, const arr& Z,
                        const arr& Y) {
  if (lo.ndim() != 2 || hi.ndim() != 2 || lo.shape(0) != hi.shape(0) || lo.shape(1) != hi.shape(1))
    throw std::invalid_argument("lo and hi must be (m, n)");
  const int m = int(lo.shape(0)), n = int(lo.shape(1));
  if (theta.size() != m) throw std::invalid_argument("theta must have m entries");
  if (Z.ndim() != 2 || Y.ndim() != 2 || Z.shape(1) != n || Y.shape(1) != m || Z.shape(0) != Y.shape(0))
    throw std::invalid_argument("Z must be (K, n) and Y (K, m)");
  MonArgs a;
  a.s = {m, n, lo.data(), hi.data(), theta.data(), tol};
  a.v = {Z.data(), Y.data(), Z.shape(0), n, 1, m, 1};
  return a;
}

// Need as (any (m,) bool, width_r (m,), hi (m, n), hi_out (m, n) bool, lo, lo_out).
static py::tuple need_tuple(const ddma::mon::Need& N) {
  const auto m = N.m, n = N.n;
  py::array_t<bool> any(m), hio({m, n}), loo({m, n});
  py::array_t<double> w(m), hv({m, n}), lv({m, n});
  for (int i = 0; i < m; ++i) {
    any.mutable_data()[i] = N.any[i];
    w.mutable_data()[i] = N.width_r[i];
  }
  for (std::size_t t = 0; t < N.hi.size(); ++t) {
    hv.mutable_data()[t] = N.hi[t];
    lv.mutable_data()[t] = N.lo[t];
    hio.mutable_data()[t] = N.hi_out[t];
    loo.mutable_data()[t] = N.lo_out[t];
  }
  return py::make_tuple(any, w, hv, hio, lv, loo);
}

// Level 2: (need, worst (m,), witness (m,) stored index or -1).
static py::tuple monitor_list(arr lo, arr hi, arr theta, double tol, arr Z, arr Y, arr z, arr y,
                              arri64m idx, arru8m status) {
  auto a = mon_args(lo, hi, theta, tol, Z, Y);
  if (z.size() != a.s.n || y.size() != a.s.m) throw std::invalid_argument("z must have n and y m entries");
  if (status.size() < a.v.K) throw std::invalid_argument("status must have K entries");
  ddma::mon::Need N(a.s.m, a.s.n);
  std::vector<ddma::mon::Worst> W(a.s.m);
  {
    py::gil_scoped_release release;
    ddma::mon::check_list(a.s, a.v, z.data(), y.data(), idx.data(), idx.size(), status.data(), N, W.data());
  }
  py::array_t<double> wg(a.s.m);
  arri64m wk(a.s.m);
  for (int i = 0; i < a.s.m; ++i) {
    wg.mutable_data()[i] = W[i].gap;
    wk.mutable_data()[i] = W[i].k;
  }
  return py::make_tuple(need_tuple(N), wg, wk);
}

static ddma::mon::Grid grid_view(const py::tuple& g, int n, int m, std::int64_t K) {
  if (g.size() != 10) throw std::invalid_argument("grid must be a tuple of 10 arrays");
  ddma::mon::Grid G;
  G.n = n;
  G.m = m;
  // The tuple keeps the arrays alive; they must already have the right type and layout
  // (no conversion: a converted copy would be freed when this function returns).
  auto i64 = [&](int k) {
    py::array x = g[k].cast<py::array>();
    if (!py::isinstance<arri64m>(x) || !(x.flags() & py::array::c_style))
      throw std::invalid_argument("grid arrays 0, 7, 8, 9 must be C-contiguous int64");
    return arri64m::ensure(x);
  };
  auto f64 = [&](int k) {
    py::array x = g[k].cast<py::array>();
    if (!py::isinstance<arr>(x) || !(x.flags() & py::array::c_style))
      throw std::invalid_argument("grid arrays 1 to 6 must be C-contiguous float64");
    return arr::ensure(x);
  };
  auto cdim = i64(0), cnt = i64(7), head = i64(8), next = i64(9);
  auto glo = f64(1), ginv = f64(2), zlo = f64(3), zhi = f64(4), ylo = f64(5), yhi = f64(6);
  if (cdim.size() != n) throw std::invalid_argument("grid: one cell count per input");
  std::int64_t C = 1;
  for (int j = 0; j < n; ++j) C *= cdim.data()[j];
  if (cnt.size() < C || head.size() < C || zlo.size() < C * n || zhi.size() < C * n ||
      ylo.size() < C * m || yhi.size() < C * m || next.size() < K)
    throw std::invalid_argument("grid arrays too small");
  G.C = C;
  G.cdim = cdim.data();
  G.glo = glo.data();
  G.ginv = ginv.data();
  G.zlo = zlo.data();
  G.zhi = zhi.data();
  G.ylo = ylo.data();
  G.yhi = yhi.data();
  G.cnt = cnt.data();
  G.head = head.data();
  G.next = next.data();
  for (std::int64_t c = 0; c < C; ++c)
    if (G.head[c] >= K) throw std::invalid_argument("grid list points beyond the data");
  return G;
}

// Level 3: (need, worst (P, m), witness (P, m), inrange (R, 3) int64 [q, k, i], gaps (R,), pairs).
static py::tuple monitor_full(arr lo, arr hi, arr theta, double tol, arr Z, arr Y, arru8m status,
                              std::int64_t first, std::int64_t last, py::object grid, bool prune) {
  auto a = mon_args(lo, hi, theta, tol, Z, Y);
  if (status.size() < a.v.K) throw std::invalid_argument("status must have K entries");
  ddma::mon::Grid G;
  const ddma::mon::Grid* gp = nullptr;
  if (!grid.is_none()) {
    G = grid_view(grid.cast<py::tuple>(), a.s.n, a.s.m, a.v.K);
    gp = &G;
  }
  ddma::mon::FullOut o;
  {
    py::gil_scoped_release release;
    o = ddma::mon::check_full(a.s, a.v, status.data(), first, last, gp, prune);
  }
  const std::int64_t P = last - first, m = a.s.m, R = std::int64_t(o.inrange.size());
  py::array_t<double> wg({P, m}), gaps(R);
  arri64m wk({P, m}), ir({R, std::int64_t(3)});
  for (std::size_t r = 0; r < o.worst.size(); ++r) {
    wg.mutable_data()[r] = o.worst[r].gap;
    wk.mutable_data()[r] = o.worst[r].k;
  }
  for (std::int64_t r = 0; r < R; ++r) {
    ir.mutable_data()[3 * r] = o.inrange[r].q;
    ir.mutable_data()[3 * r + 1] = o.inrange[r].k;
    ir.mutable_data()[3 * r + 2] = o.inrange[r].i;
    gaps.mutable_data()[r] = o.inrange[r].gap;
  }
  return py::make_tuple(need_tuple(o.need), wg, wk, ir, gaps, o.pairs);
}

// check_data: (need, count (m,), worst (m,), pair (m, 2) [later, earlier], conflicts (K,), pairs).
static py::tuple monitor_all(arr lo, arr hi, arr theta, double tol, arr Z, arr Y, bool prune) {
  auto a = mon_args(lo, hi, theta, tol, Z, Y);
  ddma::mon::AllOut o;
  {
    py::gil_scoped_release release;
    o = ddma::mon::check_all(a.s, a.v, prune);
  }
  const std::int64_t m = a.s.m, K = a.v.K;
  arri64m cnt(m), pr({m, std::int64_t(2)}), conf(K);
  py::array_t<double> wg(m);
  for (int i = 0; i < m; ++i) {
    cnt.mutable_data()[i] = o.count[i];
    wg.mutable_data()[i] = o.worst[i].gap;
    pr.mutable_data()[2 * i] = o.worst[i].a;
    pr.mutable_data()[2 * i + 1] = o.worst[i].b;
  }
  std::copy(o.conflicts.begin(), o.conflicts.end(), conf.mutable_data());
  return py::make_tuple(need_tuple(o.need), cnt, wg, pr, conf, o.pairs);
}

// Grid of the points: (cdim, glo, ginv, zlo, zhi, ylo, yhi, cnt, head, next, cell).
static py::tuple monitor_grid(arr Z, arr Y) {
  if (Z.ndim() != 2 || Y.ndim() != 2 || Z.shape(0) != Y.shape(0))
    throw std::invalid_argument("Z must be (K, n) and Y (K, m)");
  const int n = int(Z.shape(1)), m = int(Y.shape(1));
  ddma::mon::View v{Z.data(), Y.data(), Z.shape(0), n, 1, m, 1};
  ddma::mon::GridData G;
  {
    py::gil_scoped_release release;
    G = ddma::mon::build_grid(v, n, m);
  }
  auto vec_i = [](const std::vector<std::int64_t>& x) {
    arri64m a(std::int64_t(x.size()));
    std::copy(x.begin(), x.end(), a.mutable_data());
    return a;
  };
  auto mat_d = [](const std::vector<double>& x, std::int64_t r, std::int64_t c) {
    py::array_t<double> a({r, c});
    std::copy(x.begin(), x.end(), a.mutable_data());
    return a;
  };
  py::array_t<double> glo(n), ginv(n);
  std::copy(G.glo.begin(), G.glo.end(), glo.mutable_data());
  std::copy(G.ginv.begin(), G.ginv.end(), ginv.mutable_data());
  return py::make_tuple(vec_i(G.cdim), glo, ginv, mat_d(G.zlo, G.C, n), mat_d(G.zhi, G.C, n),
                        mat_d(G.ylo, G.C, m), mat_d(G.yhi, G.C, m), vec_i(G.cnt), vec_i(G.head),
                        vec_i(G.next), vec_i(G.cell));
}


// ---------------------------------------------------------------- games
using arri64 = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;
using arru64 = py::array_t<std::uint64_t, py::array::c_style | py::array::forcecast>;

// Emerson-Lei game (port of games.solve_emerson_lei): (winner int8, strategy0, strategy1).
static py::tuple solve_emerson_lei_cpp(arr8 owner, arri64 src, arri64 dst, arru64 colours,
                                       std::uint64_t used, arru64 node_colours, arr8 node_winner,
                                       arri64 child_ptr, arri64 child_idx) {
  const std::int64_t n = owner.size(), m = src.size();
  if (dst.size() != m || colours.size() != m)
    throw std::invalid_argument("src, dst and colours need one entry per edge");
  const std::int64_t nn = node_colours.size();
  if (nn < 1 || node_winner.size() != nn || child_ptr.size() != nn + 1)
    throw std::invalid_argument("tree arrays have inconsistent sizes");
  const std::int64_t* cp = child_ptr.data();
  if (cp[0] != 0 || cp[nn] != child_idx.size())
    throw std::invalid_argument("child_ptr must run from 0 to the number of children");
  for (std::int64_t k = 0; k < nn; ++k)
    if (cp[k + 1] < cp[k]) throw std::invalid_argument("child_ptr must not decrease");
  for (std::int64_t k = 0; k < child_idx.size(); ++k)
    if (child_idx.data()[k] < 0 || child_idx.data()[k] >= nn)
      throw std::invalid_argument("tree child index out of range");
  py::array_t<std::int8_t> win(n);
  py::array_t<std::int64_t> s0(n), s1(n);
  double build_seconds = 0;
  {
    py::gil_scoped_release release;
    const auto t0 = std::chrono::steady_clock::now();
    ddma::GameArena A(n, m, owner.data(), src.data(), dst.data(), colours.data(), used);
    build_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    ddma::ZTree T{node_colours.data(), node_winner.data(), child_ptr.data(), child_idx.data()};
    ddma::EmersonLeiSolver S(A, T);
    S.solve(win.mutable_data(), s0.mutable_data(), s1.mutable_data());
  }
  return py::make_tuple(win, s0, s1, build_seconds);
}

// ------------------------------------------------ finite stochastic models (one step)
// The arrays are checked once by the Python constructors; only the sizes are checked here.
static std::ptrdiff_t pair_work(const arri64& ptr, const arri64& pairs) {
  const auto n_pairs = std::ptrdiff_t(ptr.size()) - 1;
  const std::int64_t *p = ptr.data(), *k = pairs.data();
  std::ptrdiff_t work = 0;
  for (std::ptrdiff_t i = 0; i < std::ptrdiff_t(pairs.size()); ++i) {
    if (k[i] < 0 || k[i] >= n_pairs) throw std::invalid_argument("pair out of range");
    work += p[k[i] + 1] - p[k[i]];
  }
  return work;
}

static arr mean_exact(arri64 ptr, arri64 idx, arr prob, arr V, arri64 pairs) {
  const auto work = pair_work(ptr, pairs);
  arr out(pairs.size());
  double* o = out.mutable_data();
  py::gil_scoped_release release;
  ddma::mean_exact(ptr.data(), idx.data(), prob.data(), V.data(), pairs.data(), pairs.size(),
                   work, o);
  return out;
}

static arr mean_interval(arri64 ptr, arri64 idx, arr lower, arr upper, arr V, arri64 rank,
                         arri64 pairs) {
  if (rank.size() != V.size()) throw std::invalid_argument("rank and V must have one size");
  const auto work = pair_work(ptr, pairs);
  arr out(pairs.size());
  double* o = out.mutable_data();
  py::gil_scoped_release release;
  ddma::mean_interval(ptr.data(), idx.data(), lower.data(), upper.data(), V.data(), rank.data(),
                      V.size(), pairs.data(), pairs.size(), work, o);
  return out;
}

static arr mean_overlap(arri64 ptr, arri64 idx, arr lower, arr upper, arr free, arr cut, arr V,
                        arri64 rank, arri64 pairs) {
  if (rank.size() != V.size() || V.size() == 0)
    throw std::invalid_argument("rank and V must have one size");
  if (free.size() != ptr.size() - 1 || cut.size() != ptr.size() - 1)
    throw std::invalid_argument("free and cut need one number per pair");
  const auto work = pair_work(ptr, pairs);
  arr out(pairs.size());
  double* o = out.mutable_data();
  py::gil_scoped_release release;
  ddma::mean_overlap(ptr.data(), idx.data(), lower.data(), upper.data(), free.data(), cut.data(),
                     V.data(), rank.data(), V.size(), pairs.data(), pairs.size(), work, o);
  return out;
}

static arr mean_clusters(arri64 ptr, arr prob, arri64 mptr, arri64 members, arr V, bool highest,
                         arri64 pairs) {
  // clusters, not members: a cheap estimate that only decides about threads
  const auto work = pair_work(ptr, pairs) * (1 + members.size() / std::max<py::ssize_t>(1, prob.size()));
  arr out(pairs.size());
  double* o = out.mutable_data();
  py::gil_scoped_release release;
  ddma::mean_clusters(ptr.data(), prob.data(), mptr.data(), members.data(), V.data(), highest,
                      pairs.data(), pairs.size(), work, o);
  return out;
}

// A box per row moved by independent noise on a uniform grid; V in C order over the grid.
static arr mean_box_noise(arr lo, arr hi, arri64 rows, arr V, double outside, bool highest,
                          arr origin, arr width, arri64 shape,
                          py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast> wraps,
                          arri64 nptr, arr w_lo, arr w_hi, arr prob, double snap) {
  const auto d = shape.size();
  if (d < 1 || lo.ndim() != 2 || lo.shape(1) != d || hi.ndim() != 2 || hi.shape(1) != d ||
      hi.shape(0) != lo.shape(0) || origin.size() != d || width.size() != d || wraps.size() != d ||
      nptr.size() != d + 1)
    throw std::invalid_argument("one entry per axis needed");
  std::int64_t cells = 1;
  for (py::ssize_t i = 0; i < d; ++i) {
    cells *= shape.data()[i];
    if (nptr.data()[i + 1] <= nptr.data()[i]) throw std::invalid_argument("axis without noise cell");
  }
  const auto m = nptr.data()[d];
  if (nptr.data()[0] != 0 || w_lo.size() != m || w_hi.size() != m || prob.size() != m)
    throw std::invalid_argument("noise arrays must have one size");
  if (V.size() != cells) throw std::invalid_argument("V needs one value per cell");
  for (py::ssize_t i = 0; i < rows.size(); ++i)
    if (rows.data()[i] < 0 || rows.data()[i] >= lo.shape(0))
      throw std::invalid_argument("row out of range");
  const ddma::BoxNoiseGrid g{int(d), origin.data(), width.data(), shape.data(), wraps.data(),
                             nptr.data(), w_lo.data(), w_hi.data(), prob.data(), snap};
  arr out(rows.size());
  double* o = out.mutable_data();
  py::gil_scoped_release release;
  ddma::mean_box_noise(g, lo.data(), hi.data(), rows.data(), rows.size(), V.data(), outside,
                       highest, o);
  return out;
}

static py::tuple smallest_scales(arri64 x, arri64 target, arr gain, arr dist, arr need,
                                 py::ssize_t n_targets) {
  if (need.ndim() != 3 || dist.ndim() != 2 || gain.ndim() != 2)
    throw std::invalid_argument("need must be (A, V, n), gain and dist (S, n)");
  const py::ssize_t S = dist.shape(0), n = dist.shape(1), A = need.shape(0), V = need.shape(1);
  if (need.shape(2) != n || gain.shape(0) != S || gain.shape(1) != n || x.size() != S ||
      target.size() != S || n < 1 || n_targets < 0)
    throw std::invalid_argument("the arrays do not fit each other");
  for (py::ssize_t s = 0; s < S; ++s)
    if (x.data()[s] < 0 || x.data()[s] >= A || target.data()[s] < 0 ||
        target.data()[s] >= n_targets)
      throw std::invalid_argument("a sample refers to a state or a target that is not there");
  arr best({n_targets, V});
  arri64 arg({n_targets, V});
  std::fill_n(best.mutable_data(), best.size(), std::numeric_limits<double>::infinity());
  std::fill_n(arg.mutable_data(), arg.size(), std::int64_t(-1));
  double* b = best.mutable_data();
  std::int64_t* a = arg.mutable_data();
  {
    py::gil_scoped_release release;
    ddma::smallest_scales(x.data(), target.data(), gain.data(), dist.data(), S, need.data(), V, n,
                          b, a);
  }
  return py::make_tuple(best, arg);
}

// One coordinate of the mean over product-form distributions (ddma_product.hpp).
static arr product_step(arr W, arri64 next_offset, arri64 next_box, arri64 row, arri64 parent,
                        arri64 offset, arri64 box, arri64 ptr, arri64 idx, arr lower, arr upper,
                        arr rest, arr free, arr total, std::int64_t size, bool highest) {
  static_assert(sizeof(ddma::SliceBox) == 3 * sizeof(std::int64_t), "a box is three integers");
  if (box.ndim() != 3 || next_box.ndim() != 3 || box.shape(2) != 3 || next_box.shape(2) != 3 ||
      next_box.shape(1) != box.shape(1) + 1)
    throw std::invalid_argument("the boxes must have the shapes (G, n, 3) and (N, n + 1, 3)");
  const std::int64_t G = row.size(), N = next_box.shape(0), R = rest.size();
  if (parent.size() != G || box.shape(0) != G || offset.size() != G + 1 ||
      next_offset.size() != N + 1 || next_offset.data()[N] != W.size() || ptr.size() != R + 1 ||
      free.size() != R || total.size() != R || idx.size() != lower.size() || idx.size() != upper.size() || size < 1)
    throw std::invalid_argument("the arrays do not fit each other");
  for (std::int64_t g = 0; g < G; ++g)
    if (row.data()[g] < 0 || row.data()[g] >= R || parent.data()[g] < 0 || parent.data()[g] >= N)
      throw std::invalid_argument("a group refers to a row or group that is not there");
  arr out(offset.data()[G]);
  const ddma::ProductStep p{W.data(), next_offset.data(),
                            reinterpret_cast<const ddma::SliceBox*>(next_box.data()), N, row.data(),
                            parent.data(), offset.data(),
                            reinterpret_cast<const ddma::SliceBox*>(box.data()), G, box.shape(1),
                            ptr.data(), idx.data(), lower.data(), upper.data(), rest.data(),
                            free.data(), total.data(), size, highest};
  double* o = out.mutable_data();
  py::gil_scoped_release release;
  ddma::product_step(p, o);
  return out;
}

// Lowest mean under a transport budget: (mean, prob, state); the last two are empty unless
// `plans` asks for distributions that attain the mean (2 * row length entries per pair).
static py::tuple mean_transport(arri64 ptr, arri64 idx, arr lower, arr upper, arr free, arr lo, arr hi,
                                arr out_lo, arr out_hi, double order, double slack, double budget,
                                arr V, arri64 by_value, arri64 reach_ptr, arri64 reach_idx,
                                arri64 pairs, bool plans, arr centre) {
  const auto n = std::ptrdiff_t(out_lo.size());
  if (n < 1 || free.size() + 1 != ptr.size() || out_hi.size() != n || lo.size() != hi.size() || lo.size() % n ||
      (centre.size() && centre.size() != pairs.size()) ||
      V.size() != lo.size() / n + 1 || by_value.size() != V.size() ||
      (reach_ptr.size() && reach_ptr.size() != ptr.size()))
    throw std::invalid_argument("sizes do not match");
  const auto work = pair_work(ptr, pairs);
  std::vector<std::int64_t> start(pairs.size() + 1, 0);
  for (std::ptrdiff_t i = 0; i < std::ptrdiff_t(pairs.size()); ++i)
    start[i + 1] = start[i] + ptr.data()[pairs.data()[i] + 1] - ptr.data()[pairs.data()[i]];
  arr out(pairs.size()), prob(plans ? 2 * work : 0);
  arri64 state(plans ? 2 * work : 0);
  double *o = out.mutable_data(), *p = plans ? prob.mutable_data() : nullptr;
  std::int64_t* s = plans ? state.mutable_data() : nullptr;
  const ddma::BoxCosts c{lo.data(), hi.data(), out_lo.data(), out_hi.data(),
                         std::ptrdiff_t(V.size()) - 1, n, order, slack};
  const bool limited = reach_ptr.size() > 0;
  {
    py::gil_scoped_release release;
    ddma::mean_transport(ptr.data(), idx.data(), lower.data(), upper.data(), free.data(), c, budget, V.data(),
                         by_value.data(), limited ? reach_ptr.data() : nullptr,
                         limited ? reach_idx.data() : nullptr, pairs.data(), pairs.size(), work, o,
                         start.data(), p, s, centre.size() ? centre.data() : nullptr);
  }
  return py::make_tuple(out, prob, state);
}

// Lowest mean with bounds per state and per cluster: (mean, prob, state); the last two are empty
// unless `plans` asks for distributions that attain the mean.
static py::tuple mean_clustered(arri64 ptr, arri64 idx, arr lower, arr upper, arri64 cptr, arri64 cluster,
                                arr need, arr room, arr left, double escape, arr V, arri64 order,
                                arri64 rank, arri64 pairs, arri64 start, bool plans) {
  if (rank.size() != V.size() || order.size() != V.size() || cptr.size() != ptr.size() ||
      left.size() + 1 != ptr.size() || start.size() != pairs.size() + 1)
    throw std::invalid_argument("sizes do not match");
  const auto work = pair_work(ptr, pairs);
  const std::ptrdiff_t size = plans ? start.data()[pairs.size()] : 0;
  if (plans && size != std::ptrdiff_t(work) + pairs.size()) throw std::invalid_argument("sizes do not match");
  arr out(pairs.size()), prob(size);
  arri64 state(size);
  const ddma::ClusterModel m{ptr.data(), idx.data(), lower.data(), upper.data(), cptr.data(),
                             cluster.data(), need.data(), room.data(), left.data(), escape};
  double *o = out.mutable_data(), *p = plans ? prob.mutable_data() : nullptr;
  std::int64_t* s = state.mutable_data();
  {
    py::gil_scoped_release release;
    ddma::mean_clustered(m, V.data(), order.data(), rank.data(), V.size(), pairs.data(), pairs.size(),
                         8 * work, o, start.data(), p, s);
  }
  return py::make_tuple(out, prob, state);
}

// Weights of noise pieces per cell and per cluster of cells (ddma_clusters.hpp, Landing).
static py::tuple landing_weights(arri64 first, arri64 last, arru8 flag, arr weight, arri64 whole_first,
                                 arri64 whole_last, arru8 whole_flag, arri64 shape, arri64 label,
                                 arri64 ptr) {
  const std::ptrdiff_t n = shape.size(), pieces = weight.size(), pairs = whole_flag.size();
  std::int64_t states = 1, labels = 0;
  for (std::ptrdiff_t d = 0; d < n; ++d) states *= shape.data()[d];
  if (n < 1 || label.size() != ++states || first.size() != pairs * pieces * n || last.size() != first.size() ||
      flag.size() != pairs * pieces || whole_first.size() != pairs * n || whole_last.size() != pairs * n ||
      ptr.size() != pairs + 1)
    throw std::invalid_argument("sizes do not match");
  for (std::int64_t s = 0; s < states; ++s) {
    if (label.data()[s] < 0 || label.data()[s] >= states) throw std::invalid_argument("label out of range");
    labels = std::max(labels, label.data()[s] + 1);
  }
  const auto entries = ptr.data()[pairs];
  arri64 idx(entries), cluster(entries), cptr(pairs + 1);
  const ddma::Landing g{first.data(), last.data(), flag.data(), weight.data(), whole_first.data(),
                        whole_last.data(), whole_flag.data(), shape.data(), label.data(), states, labels,
                        pieces, n, ptr.data()};
  std::int64_t *i = idx.mutable_data(), *c = cluster.mutable_data(), *q = cptr.mutable_data();
  {
    py::gil_scoped_release release;
    ddma::landing_rows(g, pairs, i, q);
  }
  arr sure(entries), maybe(entries), c_sure(q[pairs]), c_maybe(q[pairs]);
  for (arr* a : {&sure, &maybe, &c_sure, &c_maybe}) std::fill_n(a->mutable_data(), a->size(), 0.0);
  double *s = sure.mutable_data(), *m = maybe.mutable_data(), *cs = c_sure.mutable_data(),
         *cm = c_maybe.mutable_data();
  {
    py::gil_scoped_release release;
    ddma::landing_weights(g, pairs, i, q, s, m, c, cs, cm);
  }
  return py::make_tuple(idx, sure, maybe, cptr, cluster, c_sure, c_maybe);
}

// Lowest mean cost of moving all mass to the states with the label want[i] (one per pair).
static arr cost_to_label(arri64 ptr, arri64 idx, arr lower, arr upper, arr free, arr lo, arr hi, arr out_lo,
                         arr out_hi, double order, double slack, arri64 label, arri64 want,
                         arri64 reach_ptr, arri64 reach_idx, arri64 pairs) {
  const auto n = std::ptrdiff_t(out_lo.size());
  if (n < 1 || free.size() + 1 != ptr.size() || out_hi.size() != n || lo.size() != hi.size() || lo.size() % n ||
      label.size() != lo.size() / n + 1 || want.size() != pairs.size() ||
      (reach_ptr.size() && reach_ptr.size() != ptr.size()))
    throw std::invalid_argument("sizes do not match");
  pair_work(ptr, pairs);
  arr out(pairs.size());
  double* o = out.mutable_data();
  const ddma::BoxCosts c{lo.data(), hi.data(), out_lo.data(), out_hi.data(),
                         std::ptrdiff_t(label.size()) - 1, n, order, slack};
  const bool limited = reach_ptr.size() > 0;
  {
    py::gil_scoped_release release;
    ddma::cost_to_label(ptr.data(), idx.data(), lower.data(), upper.data(), free.data(), c, label.data(),
                        want.data(), limited ? reach_ptr.data() : nullptr,
                        limited ? reach_idx.data() : nullptr, pairs.data(), pairs.size(), o);
  }
  return out;
}

// Decision diagrams (ddma.numerics.decision_diagrams).
static void bind_diagrams(py::module_ &mod) {
  using D = ddma::Diagrams;
  using vars = std::vector<std::int32_t>;
  using bits = py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>;
  py::class_<D>(mod, "Diagrams", "Reduced ordered binary decision diagrams")
      .def(py::init<std::size_t>())
      .def("size", &D::size)
      .def("ref", &D::ref)
      .def("unref", &D::unref)
      .def("collect", &D::collect)
      .def("variable", &D::variable)
      .def("ite", &D::ite)
      .def("and_exists", &D::and_exists)
      .def("rename", &D::rename)
      .def("count", &D::count)
      .def("support", &D::support)
      .def("dump",
           [](const D &d) {
             const auto rows = d.dump();
             py::array_t<std::int32_t> out({static_cast<py::ssize_t>(rows.size()), py::ssize_t(5)});
             auto o = out.mutable_unchecked<2>();
             for (std::size_t i = 0; i < rows.size(); ++i)
               for (int k = 0; k < 5; ++k) o(i, k) = rows[i][k];
             return out;
           })
      .def("node", &D::node)
      .def("from_table",
           [](D &d, const vars &v, const bits &t) {
             if (v.size() > 30 || t.size() != std::ptrdiff_t(1) << v.size())
               throw std::invalid_argument("the table must hold 2^k values, k <= 30");
             return d.from_table(v, t.data());
           })
      .def("evaluate", [](const D &d, D::id f, const bits &x) {
        if (x.ndim() != 2) throw std::invalid_argument("x must be (rows, variables)");
        bits out(x.shape(0));
        d.evaluate(f, x.data(), x.shape(0), x.shape(1), out.mutable_data());
        return out;
      });
}

PYBIND11_MODULE(_core, mod) {
  bind_diagrams(mod);
  mod.def("mean_box_noise", &mean_box_noise,
          "Extreme mean of V per row (a box moved by independent noise on a uniform grid)");
  mod.def("product_step", &product_step,
          "Lowest or highest mean over one coordinate of product-form distributions");
  mod.def("mean_clustered", &mean_clustered, "Lowest mean of V per pair (bounds per state and cluster)");
  mod.def("landing_weights", &landing_weights, "Weights of noise pieces per cell and per cluster of cells");
  mod.def("smallest_scales", &smallest_scales,
          "Smallest scale per target set and piece of a cell, and the sample that attains it");
  mod.def("cost_to_label", &cost_to_label, "Lowest mean cost of moving a pair's mass to a label");
  mod.def("mean_transport", &mean_transport, "Lowest mean of V per pair (transport budget)");
  mod.def("mean_exact", &mean_exact, "Mean of V per pair (one distribution)");
  mod.def("mean_interval", &mean_interval, "Extreme mean of V per pair (probability bounds)");
  mod.def("mean_overlap", &mean_overlap,
          "Lowest mean of V per pair (probability bounds, a share may go anywhere)");
  mod.def("mean_clusters", &mean_clusters, "Extreme mean of V per pair (fixed cluster masses)");
  mod.def("monitor_list", &monitor_list, "Monitor level 2: one point against a list");
  mod.def("monitor_full", &monitor_full, "Monitor level 3: points [first, last) against all earlier ones");
  mod.def("monitor_all", &monitor_all, "check_data: all pairs");
  mod.def("monitor_grid", &monitor_grid, "Cell grid of the points (for pruning)");
  mod.def("abstraction_rows", &abstraction_rows,
          "Fill the transitions of the state cells qs (all inputs) in place");
  mod.def("abstraction_pairs", &abstraction_pairs,
          "Transitions of the pairs (Q[k], P[k]): (enabled, first, last)");
  mod.doc() = "Compiled kernels for ddma";
  mod.def("box_cells", &box_cells, "Successor cells of all pairs of a box abstraction (ptr, idx)",
          py::arg("first"), py::arg("last"), py::arg("enabled"), py::arg("shape"),
          py::arg("parts_first") = py::none(), py::arg("parts_last") = py::none());
  mod.def("solve_emerson_lei", &solve_emerson_lei_cpp,
          "Emerson-Lei game, McNaughton-Zielonka over the Zielonka tree: (winner, strategy0, "
          "strategy1, seconds spent building the arena rows)");
  mod.def("fit_sigma", &fit_sigma, "Fixed-partition simulating map (lower, upper)",
          py::arg("Z"), py::arg("Y"), py::arg("edges"), py::arg("theta"), py::arg("signs"),
          py::arg("single") = false);
  mod.def("cone_bounds", &cone_bounds,
          "Point bounds of the growth cones of exact values (lower, upper)", py::arg("z_lo"),
          py::arg("z_hi"), py::arg("fracs"), py::arg("fvals"), py::arg("row"), py::arg("pos_hi"),
          py::arg("neg_lo"));
  mod.def("small_lp_rows", &small_lp_rows,
          "Covering LPs min 1.theta s.t. A theta >= B[:, r], 0 <= theta <= T: (theta, status)",
          py::arg("A"), py::arg("B"), py::arg("theta_max"), py::arg("bland") = false);
  mod.def("box_all_in", &box_all_in, "good[q, p]: p enabled at q, all successors in W");
  mod.def("safety", &safety, "Maximal controlled invariant (W, allowed, rounds)",
          py::arg("first"), py::arg("last"), py::arg("enabled"), py::arg("shape"),
          py::arg("safe"), py::arg("fixed") = py::none());
  mod.def("reach_avoid", &reach_avoid, "Reach-avoid (R, value, allowed, rounds)");
  mod.def("growth_vertices", &growth_vertices, "Growth-cone bounds at the grid vertices (lo, up)",
          py::arg("Z"), py::arg("y"), py::arg("edges"), py::arg("g_lo"), py::arg("g_hi"),
          py::arg("theta"));
  mod.def("set_num_threads", &ddma::set_num_threads,
          "Threads used by the kernels (0 = OpenMP default: OMP_NUM_THREADS or all cores)",
          py::arg("n"));
  mod.def("get_num_threads", &ddma::num_threads, "Threads the kernels will use");
  mod.def("openmp_available", &ddma::openmp_available, "Whether the kernel was built with OpenMP");
  mod.def("_set_scatter_mode", [](int m) { ddma::scatter_mode() = m; },
          "Internal (benchmarks/tests): 0 auto, 1 direct, 2 bucketed, 3 private");
  mod.def("_set_chunk_entries", [](std::ptrdiff_t c) { ddma::chunk_entries() = c > 0 ? c : (std::ptrdiff_t(1) << 20); },
          "Internal (benchmarks/tests): values written per round in the bucketed mode");
  mod.def("growth_local", &growth_local, "Per-cell cone bounds, 'cell' or 'slab' (lo, up)",
          py::arg("Z"), py::arg("y"), py::arg("edges"), py::arg("g_lo"), py::arg("g_hi"),
          py::arg("theta"), py::arg("slab"));
}
