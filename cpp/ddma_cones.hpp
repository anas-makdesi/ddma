// ddma_cones.hpp -- point bounds of the growth cones of exact values (Jacobian image).
//
// Compiled form of the loop in ddma.jacobian_image.JacobianBoundImage._cone_bounds
// (thesis Sec. 3.1.2, eqs. (3.10)-(3.11)). For box i (z_lo, z_hi: k x d) and evaluation
// point c (fracs: T x d, the point is z_lo + frac * (z_hi - z_lo)) with exact value
// f(p) = fvals[row[c, i]] (M x m), and for every output o:
//
//   rise = sum_j max((z_hi_j - p_j) J+_oj, (p_j - z_lo_j) J-_oj)   (J+ = max(J_hi, 0),
//   fall = sum_j max((z_hi_j - p_j) J-_oj, (p_j - z_lo_j) J+_oj)    J- = max(-J_lo, 0))
//   upper_io = min over c of f_o(p) + rise,  lower_io = max over c of f_o(p) - fall.
//
// Same IEEE operations in the same order as the NumPy code (built with -ffp-contract=off):
// the sums over j are those of numpy.sum over a contiguous last axis (left to right below
// 8 terms, NumPy's 8-way pairwise blocks from 8 terms on), and minimum / maximum propagate
// NaN as numpy.minimum / numpy.maximum do. So both give identical bounds (bit for bit up to
// the sign of a zero, which NumPy's own vector loops do not fix either). Boxes are
// independent: threads split them and write disjoint rows, so the result does not depend
// on the number of threads.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "ddma_parallel.hpp"

namespace ddma {

// numpy.add.reduce over a contiguous axis of n terms (pairwise_sum for n <= 128; larger
// n splits in halves at a multiple of 8, as NumPy does).
inline double numpy_sum(const double* a, std::ptrdiff_t n) {
  if (n < 8) {
    double r = 0.0;  // as np.add.reduce: a sum of signed zeros is +0.0
    for (std::ptrdiff_t i = 0; i < n; ++i) r = r + a[i];
    return r;
  }
  if (n <= 128) {
    double r[8];
    for (int j = 0; j < 8; ++j) r[j] = a[j];
    std::ptrdiff_t i = 8;
    for (; i < n - (n % 8); i += 8)
      for (int j = 0; j < 8; ++j) r[j] = r[j] + a[i + j];
    double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; ++i) res = res + a[i];
    return 0.0 + res;
  }
  std::ptrdiff_t n2 = n / 2;
  n2 -= n2 % 8;
  return numpy_sum(a, n2) + numpy_sum(a + n2, n - n2);
}

inline double np_min(double a, double b) {
  if (std::isnan(a)) return a;
  if (std::isnan(b)) return b;
  return a < b ? a : b;  // ties: the second operand, as NumPy's loops
}
inline double np_max(double a, double b) {
  if (std::isnan(a)) return a;
  if (std::isnan(b)) return b;
  return a > b ? a : b;
}

// z_lo, z_hi (k x d), fracs (T x d), fvals (M x m), row (T x k), pos_hi, neg_lo (m x d);
// lower, upper (k x m) out. All C order.
inline void cone_bounds(const double* z_lo, const double* z_hi, std::ptrdiff_t k, int d,
                        const double* fracs, std::ptrdiff_t T, const double* fvals, int m,
                        const std::int64_t* row, const double* pos_hi, const double* neg_lo,
                        double* lower, double* upper) {
  const double inf = std::numeric_limits<double>::infinity();
  const std::ptrdiff_t block = 256;
  const std::ptrdiff_t n_tasks = (k + block - 1) / block;
  parallel_tasks(n_tasks, k * T * m * d, [&](std::ptrdiff_t t) {
    std::vector<double> p(d), above(d), below(d), tr(d), tf(d);
    const std::ptrdiff_t i0 = t * block, i1 = std::min(k, i0 + block);
    for (std::ptrdiff_t i = i0; i < i1; ++i) {
      const double* lo = z_lo + i * d;
      const double* hi = z_hi + i * d;
      double* up = upper + i * m;
      double* lw = lower + i * m;
      for (int o = 0; o < m; ++o) {
        up[o] = inf;
        lw[o] = -inf;
      }
      for (std::ptrdiff_t c = 0; c < T; ++c) {
        const double* fr = fracs + c * d;
        for (int j = 0; j < d; ++j) {
          const double w = hi[j] - lo[j];
          p[j] = lo[j] + fr[j] * w;
          above[j] = hi[j] - p[j];
          below[j] = p[j] - lo[j];
        }
        const double* fp = fvals + row[c * k + i] * m;
        for (int o = 0; o < m; ++o) {
          const double* ph = pos_hi + std::ptrdiff_t(o) * d;
          const double* nl = neg_lo + std::ptrdiff_t(o) * d;
          for (int j = 0; j < d; ++j) {
            tr[j] = np_max(above[j] * ph[j], below[j] * nl[j]);
            tf[j] = np_max(above[j] * nl[j], below[j] * ph[j]);
          }
          const double rise = numpy_sum(tr.data(), d);
          const double fall = numpy_sum(tf.data(), d);
          up[o] = np_min(up[o], fp[o] + rise);
          lw[o] = np_max(lw[o], fp[o] - fall);
        }
      }
    }
  });
}

}  // namespace ddma
