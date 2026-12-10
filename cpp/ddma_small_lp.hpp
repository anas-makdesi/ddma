// ddma_small_lp.hpp -- a simplex method for small covering linear programs.
//
// For A (P x n, entries >= 0, C order) and each column b of B (P x R, C order):
//
//     minimise 1 . theta  subject to  A theta >= b,  0 <= theta <= T,
//
// solved by the primal simplex method on the dual program
//
//     maximise b . y - T 1 . z  subject to  A^T y - z + s = 1,  y, z, s >= 0,
//
// with an explicit n x n basis inverse. The prices pi = c_B B^-1 are the primal point.
// This is the compiled form of ddma/_small_lp.py (solve_rows_numpy): the same IEEE
// operations in the same order (built with -ffp-contract=off) and the same tie breaks,
// so both give bit-identical results. See the Python module for the method and sources.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace ddma {

namespace small_lp {
constexpr double TOL = 1e-12;
constexpr double PIVOT_TOL = 1e-11;
constexpr int OPTIMAL = 0, ITERATION_LIMIT = 1, INFEASIBLE = 2, FEASIBLE = 3;
}  // namespace small_lp

// One program: b has stride bs (column of B). theta (n) out. Returns the status.
inline int small_lp_one(const double* A, const double* a_sum, const double* b,
                        std::ptrdiff_t bs, std::ptrdiff_t P, int n, double T, bool bland,
                        double* theta) {
  using namespace small_lp;
  for (int k = 0; k < n; ++k) theta[k] = 0.0;
  for (std::ptrdiff_t j = 0; j < P; ++j)
    if (a_sum[j] == 0.0 && b[j * bs] > 0.0) return INFEASIBLE;
  std::vector<double> Binv(std::size_t(n) * n, 0.0), x(n, 1.0), cB(n, 0.0), pi(n), d(n),
      row(n), col(n);
  std::vector<std::ptrdiff_t> basis(n);
  for (int i = 0; i < n; ++i) {
    Binv[std::size_t(i) * n + i] = 1.0;
    basis[i] = P + n + i;
  }
  int stalled = 0;
  const std::ptrdiff_t max_iter = 100 * std::ptrdiff_t(n + 1) * (n + 1) + 1000;
  const double inf = std::numeric_limits<double>::infinity();
  for (std::ptrdiff_t it = 0; it < max_iter; ++it) {
    for (int k = 0; k < n; ++k) {
      double acc = 0.0;
      for (int i = 0; i < n; ++i) acc = acc + cB[i] * Binv[std::size_t(i) * n + k];
      pi[k] = acc;
    }
    double pmax = 0.0;
    for (int k = 0; k < n; ++k) pmax = std::max(pmax, std::fabs(pi[k]));
    std::ptrdiff_t enter = -1;
    double best = -inf;
    for (std::ptrdiff_t j = 0; j < P; ++j) {
      const double* a = A + j * n;
      double s = n ? a[0] * pi[0] : 0.0;
      for (int k = 1; k < n; ++k) s = s + a[k] * pi[k];
      const double bj = b[j * bs];
      const double rc = bj - s;
      if (!(rc > TOL * (std::fabs(bj) + std::fabs(s)))) continue;
      if (bland) {
        enter = j;
        break;
      }
      const double score = rc / a_sum[j];
      if (score > best) {  // first maximum wins, as numpy.argmax
        best = score;
        enter = j;
      }
    }
    if (enter < 0 || !bland) {
      for (int i = 0; i < n; ++i) {
        const double rz = pi[i] - T;
        if (rz > TOL * T && ((!bland && rz > best) || (bland && enter < 0))) {
          enter = P + i;
          best = rz;
        }
      }
      for (int i = 0; i < n; ++i) {
        const double rs = -pi[i];
        if (rs > TOL * pmax && ((!bland && rs > best) || (bland && enter < 0))) {
          enter = P + n + i;
          best = rs;
        }
      }
    }
    if (enter < 0) {  // primal feasible; optimal if the basis is still dual feasible
      double xmax = 0.0;
      for (int i = 0; i < n; ++i) xmax = std::max(xmax, std::fabs(x[i]));
      bool ok = true;
      for (int i = 0; i < n; ++i)
        if (!(x[i] >= -PIVOT_TOL * xmax)) ok = false;
      for (int k = 0; k < n; ++k) theta[k] = pi[k];
      return ok ? OPTIMAL : FEASIBLE;
    }
    double c_enter;
    if (enter < P) {
      const double* a = A + enter * n;
      for (int k = 0; k < n; ++k) col[k] = a[k];
      for (int i = 0; i < n; ++i) {
        double acc = 0.0;
        for (int k = 0; k < n; ++k) acc = acc + Binv[std::size_t(i) * n + k] * col[k];
        d[i] = acc;
      }
      c_enter = b[enter * bs];
    } else if (enter < P + n) {
      const auto m = enter - P;
      for (int i = 0; i < n; ++i) d[i] = -Binv[std::size_t(i) * n + m];
      c_enter = -T;
    } else {
      const auto m = enter - P - n;
      for (int i = 0; i < n; ++i) d[i] = Binv[std::size_t(i) * n + m];
      c_enter = 0.0;
    }
    double dmax = 0.0;
    for (int i = 0; i < n; ++i) dmax = std::max(dmax, std::fabs(d[i]));
    int leave = -1;
    double ratio = inf;
    for (int i = 0; i < n; ++i) {
      if (!(d[i] > PIVOT_TOL * dmax)) continue;
      const double t = std::max(x[i], 0.0) / d[i];
      bool better;
      if (leave < 0 || t < ratio)
        better = true;
      else if (t == ratio)
        better = bland ? basis[i] < basis[leave]
                       : (d[i] > d[leave] || (d[i] == d[leave] && basis[i] < basis[leave]));
      else
        better = false;
      if (better) {
        leave = i;
        ratio = t;
      }
    }
    if (leave < 0) {
      for (int k = 0; k < n; ++k) theta[k] = 0.0;
      return INFEASIBLE;
    }
    double xmax = 0.0;
    for (int i = 0; i < n; ++i) xmax = std::max(xmax, std::fabs(x[i]));
    stalled = ratio <= PIVOT_TOL * xmax ? stalled + 1 : 0;
    if (stalled > 2 * n + 10) bland = true;
    const double piv = d[leave];
    const double xl = std::max(x[leave], 0.0) / piv;
    for (int k = 0; k < n; ++k) row[k] = Binv[std::size_t(leave) * n + k] / piv;
    for (int i = 0; i < n; ++i) {
      if (i == leave) continue;
      const double di = d[i];
      x[i] = x[i] - di * xl;
      for (int k = 0; k < n; ++k)
        Binv[std::size_t(i) * n + k] = Binv[std::size_t(i) * n + k] - di * row[k];
    }
    x[leave] = xl;
    for (int k = 0; k < n; ++k) Binv[std::size_t(leave) * n + k] = row[k];
    basis[leave] = enter;
    cB[leave] = c_enter;
  }
  for (int k = 0; k < n; ++k) theta[k] = 0.0;
  return small_lp::ITERATION_LIMIT;
}

// All R programs: theta (R x n, C order), status (R).
inline void small_lp_rows(const double* A, const double* B, std::ptrdiff_t P, int n,
                          std::ptrdiff_t R, double T, bool bland, double* theta,
                          std::int64_t* status) {
  std::vector<double> a_sum(P);
  for (std::ptrdiff_t j = 0; j < P; ++j) {
    const double* a = A + j * n;
    double acc = n ? a[0] : 0.0;
    for (int k = 1; k < n; ++k) acc = acc + a[k];
    a_sum[j] = acc;
  }
  for (std::ptrdiff_t r = 0; r < R; ++r)
    status[r] = small_lp_one(A, a_sum.data(), B + r, R, P, n, T, bland, theta + r * n);
}

}  // namespace ddma
