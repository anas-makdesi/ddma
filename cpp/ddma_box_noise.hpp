// ddma_box_noise.hpp -- lowest and highest mean of a value on a uniform grid when the next state
// lies in a box moved by independent noise (ddma.methods.guided_abstraction).
//
// Pair k has a box [lo, hi] without noise. The noise of each axis is cut into intervals
// [w_lo, w_hi] with a probability, and a noise cell is a product of such intervals. The next cell
// is then some cell that meets [lo + w_lo, hi + w_hi], and the lowest mean is the sum over the
// noise cells of their probability times the smallest value on those cells (the set-valued
// model of Gracia and Lahijanian 2025; eqs. (5), (6) of Nazeri et al. 2026).
//
// The cells hit by one noise cell are a product of index ranges, so the smallest value is taken
// axis by axis: the values on the box around all ranges are read once (axes without noise are taken
// out at once), and each axis with noise is then replaced by its noise intervals.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "ddma_stochastic.hpp"

namespace ddma {

constexpr double kNoValue = std::numeric_limits<double>::infinity();

struct BoxNoiseGrid {
  int d;
  const double* origin;        // first edge per axis
  const double* width;         // cell width per axis
  const std::int64_t* shape;   // cells per axis
  const std::uint8_t* wraps;   // per axis: periodic
  const std::int64_t* nptr;    // noise intervals of axis i: nptr[i]..nptr[i + 1]
  const double* w_lo;
  const double* w_hi;
  const double* prob;
  double snap;  // an end this close to an edge (in cells) is read as on it
};

// std::floor for numbers of moderate size, without a call into the library.
inline double floor_small(double v) {
  if (!(std::abs(v) < 1e15)) return std::floor(v);
  const double t = double(std::int64_t(v));
  return t > v ? t - 1.0 : t;
}

// Cells of axis i that meet [a, b]: first..last. On an axis that does not wrap, -1 and n stand for
// the outside, and the last cell is closed at its upper end. On one that does, last - first < n.
inline void cell_range(const BoxNoiseGrid& g, int i, double a, double b, std::int64_t& first,
                       std::int64_t& last) {
  const double n = double(g.shape[i]);
  double s = (a - g.origin[i]) / g.width[i], t = (b - g.origin[i]) / g.width[i];
  if (g.wraps[i]) {
    const double f = floor_small(s + g.snap), l = floor_small(t + g.snap);
    const double shift = floor_small(f / n) * n;
    first = std::int64_t(f - shift);
    last = first + std::int64_t(std::min(l - f, n - 1));
    return;
  }
  auto index = [&](double v) {
    if (std::abs(v - n) <= g.snap) return n - 1;
    return std::min(std::max(floor_small(v + g.snap), -1.0), n);
  };
  first = std::int64_t(index(s));
  last = std::int64_t(index(t));
}

inline void mean_box_noise(const BoxNoiseGrid& g, const double* lo, const double* hi,
                           const std::int64_t* rows, std::ptrdiff_t n, const double* V,
                           double outside, bool highest, double* out) {
  const int d = g.d;
  std::vector<std::int64_t> stride(d, 1);
  for (int i = d - 2; i >= 0; --i) stride[i] = stride[i + 1] * g.shape[i + 1];
  for_pairs(n, n * 64, [&](std::ptrdiff_t from, std::ptrdiff_t to) {
    std::vector<std::int64_t> first(g.nptr[d]), last(g.nptr[d]), base(d), size(d), at(d),
        count(d);
    std::vector<std::vector<std::int64_t>> step(d);  // per axis: offset in V, -1 outside
    std::vector<double> A, B, row, p(g.nptr[d]);
    std::vector<std::ptrdiff_t> jump(d);  // step in A per axis, 0 for an axis with one interval
    for (std::ptrdiff_t k = from; k < to; ++k) {
      const double *a = lo + rows[k] * d, *b = hi + rows[k] * d;
      std::ptrdiff_t total = 1;
      for (int i = 0; i < d; ++i) {
        std::int64_t low = 0, high = 0;
        std::int64_t t = g.nptr[i];  // next free place; intervals with the same cells are joined
        for (std::int64_t j = g.nptr[i]; j < g.nptr[i + 1]; ++j) {
          std::int64_t f, l;
          cell_range(g, i, a[i] + g.w_lo[j], b[i] + g.w_hi[j], f, l);
          low = j == g.nptr[i] ? f : std::min(low, f);
          high = j == g.nptr[i] ? l : std::max(high, l);
          if (t > g.nptr[i] && first[t - 1] == f && last[t - 1] == l) {
            p[t - 1] += g.prob[j];
          } else {
            first[t] = f;
            last[t] = l;
            p[t++] = g.prob[j];
          }
        }
        count[i] = t - g.nptr[i];
        base[i] = low;
        size[i] = high - low + 1;
        step[i].resize(size[i]);
        for (std::int64_t c = 0; c < size[i]; ++c) {
          const std::int64_t q = low + c;
          step[i][c] = g.wraps[i] ? (q % g.shape[i]) * stride[i]
                       : (q < 0 || q >= g.shape[i]) ? -1 : q * stride[i];
        }
        total *= size[i];
      }
      // the values on the box around all ranges, with the axes without noise already taken out
      std::ptrdiff_t kept = 1;
      for (int i = d - 1; i >= 0; --i) {
        const bool noisy = count[i] > 1;
        jump[i] = noisy ? kept : 0;
        if (noisy) kept *= size[i];
      }
      A.assign(kept, highest ? -kNoValue : kNoValue);
      std::fill(at.begin(), at.end(), 0);
      const std::int64_t inner = size[d - 1];
      const auto& tail = step[d - 1];
      const bool run = tail[0] >= 0 && tail[inner - 1] - tail[0] == inner - 1;  // no gap, no wrap
      row.resize(inner);
      for (std::ptrdiff_t e = 0; e < total; e += inner) {
        std::int64_t q = 0;
        std::ptrdiff_t to_cell = 0;
        bool in = true;
        for (int i = 0; i < d - 1; ++i) {
          if (step[i][at[i]] < 0) in = false;
          else q += step[i][at[i]];
          to_cell += at[i] * jump[i];
        }
        const double* v = row.data();
        if (in && run) {
          v = V + q + tail[0];
        } else {
          for (std::int64_t c = 0; c < inner; ++c)
            row[c] = in && tail[c] >= 0 ? V[q + tail[c]] : outside;
        }
        double* dst = A.data() + to_cell;
        if (jump[d - 1]) {
          if (highest)
            for (std::int64_t c = 0; c < inner; ++c) dst[c] = std::max(dst[c], v[c]);
          else
            for (std::int64_t c = 0; c < inner; ++c) dst[c] = std::min(dst[c], v[c]);
        } else {
          for (std::int64_t c = 0; c < inner; ++c)
            dst[0] = highest ? std::max(dst[0], v[c]) : std::min(dst[0], v[c]);
        }
        for (int i = d - 2; i >= 0; --i) {
          if (++at[i] < size[i]) break;
          at[i] = 0;
        }
      }
      // axis by axis, last one first: cells -> noise intervals
      std::ptrdiff_t left = kept, right = 1;
      for (int i = d - 1; i >= 0; --i) {
        if (!jump[i]) continue;
        const std::int64_t m = count[i];
        left /= size[i];
        B.resize(left * m * right);
        for (std::ptrdiff_t l = 0; l < left; ++l) {
          const double* src = A.data() + l * size[i] * right;
          for (std::int64_t j = 0; j < m; ++j) {
            double* dst = B.data() + (l * m + j) * right;
            const std::int64_t f = first[g.nptr[i] + j] - base[i];
            const std::int64_t e = last[g.nptr[i] + j] - base[i];
            if (right == 1) {
              double v = src[f];
              for (std::int64_t c = f + 1; c <= e; ++c)
                v = highest ? std::max(v, src[c]) : std::min(v, src[c]);
              *dst = v;
              continue;
            }
            std::copy(src + f * right, src + (f + 1) * right, dst);
            for (std::int64_t c = f + 1; c <= e; ++c) {
              const double* s = src + c * right;
              if (highest)
                for (std::ptrdiff_t r = 0; r < right; ++r) dst[r] = std::max(dst[r], s[r]);
              else
                for (std::ptrdiff_t r = 0; r < right; ++r) dst[r] = std::min(dst[r], s[r]);
            }
          }
        }
        A.swap(B);
        right *= m;
      }
      // weighted sum, last axis first
      std::ptrdiff_t cells = right;
      for (int i = d - 1; i >= 0; --i) {
        const std::int64_t m = count[i];
        cells /= m;
        for (std::ptrdiff_t c = 0; c < cells; ++c) {
          double s = 0.0;
          for (std::int64_t j = 0; j < m; ++j) s += p[g.nptr[i] + j] * A[c * m + j];
          A[c] = s;
        }
      }
      out[k] = A[0];
    }
  });
}

}  // namespace ddma
