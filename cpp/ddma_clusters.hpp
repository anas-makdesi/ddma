// ddma_clusters.hpp -- kernels of ddma.methods.polytopic_abstraction: distributions bounded per
// next state, per cluster of next states, and by the mass that may land anywhere else.
//
// The NumPy versions in polytopic_abstraction.py take the same steps in the same order, so both
// give the same bits, for any number of threads.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "ddma_stochastic.hpp"

namespace ddma {

// mass left over, below which it counts as rounding (as in finite_stochastic.py)
constexpr double kFreeMass = 2e-15;

struct ClusterModel {
  const std::int64_t *ptr, *idx;       // rows of next states, increasing
  const double *lower, *upper;         // bounds per next state
  const std::int64_t *cptr, *cluster;  // clusters of a pair; cluster number of each entry
  const double *need, *room;           // per cluster: lower bound minus the sum of `lower` in it;
                                       // upper minus lower bound
  const double* left;                  // per pair: 1 minus the sum of the lower bounds
  double escape;                       // mass that may land outside the row
};

// Lowest mean of V over the distributions of each pair. `order`: states by V, smallest first;
// `rank` its inverse. With `prob`, also distributions that attain it: row i starts at start[i]
// and holds the entries of the pair and, last, the state that gets the escaping mass.
inline void mean_clustered(const ClusterModel& m, const double* V, const std::int64_t* order,
                           const std::int64_t* rank, std::ptrdiff_t n_states,
                           const std::int64_t* pairs, std::ptrdiff_t n, std::ptrdiff_t work,
                           double* out, const std::int64_t* start, double* prob,
                           std::int64_t* state) {
  for_pairs(n, work, [&](std::ptrdiff_t a, std::ptrdiff_t b) {
    std::vector<std::pair<std::int64_t, std::int64_t>> best;  // (rank, entry)
    std::vector<double> mass, need, room;
    for (std::ptrdiff_t i = a; i < b; ++i) {
      const std::int64_t k = pairs[i], e0 = m.ptr[k], e1 = m.ptr[k + 1], c0 = m.cptr[k];
      const std::ptrdiff_t size = e1 - e0;
      best.clear();
      for (std::int64_t e = e0; e < e1; ++e) best.emplace_back(rank[m.idx[e]], e - e0);
      std::sort(best.begin(), best.end());
      mass.assign(m.lower + e0, m.lower + e1);
      need.assign(m.need + c0, m.need + m.cptr[k + 1]);
      room.assign(m.room + c0, m.room + m.cptr[k + 1]);
      for (const auto& p : best) {
        const std::int64_t j = p.second, c = m.cluster[e0 + j] - c0;
        const double take = std::min(need[c], m.upper[e0 + j] - mass[j]);
        if (take > 0) mass[j] += take, need[c] -= take;
      }
      // the best state that the row does not hold
      std::int64_t out_rank = -1;
      if (m.escape > 0 && size < n_states) {
        out_rank = 0;
        while (out_rank < size && best[out_rank].first == out_rank) ++out_rank;
      }
      double left = m.left[k], lost = 0.0;
      bool waiting = out_rank >= 0;
      for (const auto& p : best) {
        if (left <= 0) break;
        if (waiting && out_rank < p.first) {
          lost = std::min(m.escape, left), left -= lost, waiting = false;
          if (left <= 0) break;
        }
        const std::int64_t j = p.second, c = m.cluster[e0 + j] - c0;
        const double take = std::min(left, std::min(room[c], m.upper[e0 + j] - mass[j]));
        if (take > 0) mass[j] += take, room[c] -= take, left -= take;
      }
      if (waiting && left > 0) lost = std::min(m.escape, left), left -= lost;
      if (left > 0) mass[best[0].second] += left;  // rounding, against the caller
      for (std::ptrdiff_t r = size; left < 0 && r-- > 0;) {
        const double take = std::min(-left, mass[best[r].second]);
        mass[best[r].second] -= take, left += take;
      }
      const std::int64_t to = out_rank >= 0 ? order[out_rank] : m.idx[e0];
      double s = 0.0;
      for (std::ptrdiff_t j = 0; j < size; ++j) s += mass[j] * V[m.idx[e0 + j]];
      out[i] = s + lost * V[to];
      if (prob) {
        std::copy(mass.begin(), mass.end(), prob + start[i]);
        std::copy(m.idx + e0, m.idx + e1, state + start[i]);
        prob[start[i] + size] = lost;
        state[start[i] + size] = to;
      }
    }
  });
}

// Weights of the pieces of the noise that surely, and that possibly, land in each cell and in each
// cluster of cells. Piece c of pair i lands in the cells first..last (n axes); flag bit 1: it may
// miss the grid, bit 2: it surely does. The row of pair i holds the cells of the box
// whole_first..whole_last in order, then the outside if whole_flag has bit 1; whole_flag bit 2: no
// cells at all. Along a periodic axis the numbers run on past the shape. ptr: where the rows of
// cells start. label: the cluster of every cell and, last, of the outside, in 0..labels-1.
struct Landing {
  const std::int64_t *first, *last;  // (pairs, pieces, n)
  const std::uint8_t* flag;          // (pairs, pieces)
  const double* weight;              // (pieces,)
  const std::int64_t *whole_first, *whole_last;
  const std::uint8_t* whole_flag;
  const std::int64_t *shape, *label;
  std::int64_t states, labels;
  std::ptrdiff_t pieces, n;
  const std::int64_t* ptr;
};

// Visit the box lo..hi inside the box a..b in row-major order: f(position in a..b, coordinates).
template <class F>
inline void visit_box(const std::int64_t* lo, const std::int64_t* hi, const std::int64_t* a,
                      const std::int64_t* b, std::ptrdiff_t n, std::vector<std::int64_t>& x, F f) {
  x.assign(lo, lo + n);
  while (true) {
    std::int64_t at = 0;
    for (std::ptrdiff_t d = 0; d < n; ++d) at = at * (b[d] - a[d] + 1) + x[d] - a[d];
    for (; x[n - 1] <= hi[n - 1]; ++x[n - 1]) f(at++, x);
    std::ptrdiff_t d = n - 1;
    x[d] = lo[d];
    while (--d >= 0) {
      if (++x[d] <= hi[d]) break;
      x[d] = lo[d];
    }
    if (d < 0) return;
  }
}

// The cells of every row and the first cluster of every pair: idx, cptr (pairs + 1 numbers).
inline void landing_rows(const Landing& g, std::ptrdiff_t pairs, std::int64_t* idx, std::int64_t* cptr) {
  const std::ptrdiff_t n = g.n;
  cptr[0] = 0;
  for_pairs(pairs, g.ptr[pairs], [&](std::ptrdiff_t i0, std::ptrdiff_t i1) {
    std::vector<std::int64_t> x(n), seen(g.labels, -1);
    for (std::ptrdiff_t i = i0; i < i1; ++i) {
      const std::int64_t *A = g.whole_first + i * n, *B = g.whole_last + i * n, e0 = g.ptr[i];
      if (!(g.whole_flag[i] & 2))
        visit_box(A, B, A, B, n, x, [&](std::int64_t at, const std::vector<std::int64_t>& y) {
          std::int64_t cell = 0;
          for (std::ptrdiff_t d = 0; d < n; ++d) cell = cell * g.shape[d] + y[d] % g.shape[d];
          idx[e0 + at] = cell;
        });
      if (g.whole_flag[i] & 1) idx[g.ptr[i + 1] - 1] = g.states - 1;
      std::int64_t count = 0;
      for (std::int64_t e = e0; e < g.ptr[i + 1]; ++e) {
        std::int64_t& last = seen[g.label[idx[e]]];
        if (last != i) last = i, ++count;
      }
      cptr[i + 1] = count;
    }
  });
  for (std::ptrdiff_t i = 0; i < pairs; ++i) cptr[i + 1] += cptr[i];
}

// The clusters of a pair are numbered by increasing label.
inline void landing_weights(const Landing& g, std::ptrdiff_t pairs, const std::int64_t* idx,
                            const std::int64_t* cptr, double* sure, double* maybe, std::int64_t* cluster,
                            double* c_sure, double* c_maybe) {
  const std::ptrdiff_t n = g.n;
  for_pairs(pairs, pairs * g.pieces * 8, [&](std::ptrdiff_t i0, std::ptrdiff_t i1) {
    std::vector<std::int64_t> x(n), own, number(g.labels, -1), seen(g.labels, -1);
    for (std::ptrdiff_t i = i0; i < i1; ++i) {
      const std::int64_t *A = g.whole_first + i * n, *B = g.whole_last + i * n;
      const std::int64_t e0 = g.ptr[i], e1 = g.ptr[i + 1], e_out = e1 - 1;
      own.clear();
      for (std::int64_t e = e0; e < e1; ++e) own.push_back(g.label[idx[e]]);
      std::sort(own.begin(), own.end());
      own.erase(std::unique(own.begin(), own.end()), own.end());
      for (std::size_t q = 0; q < own.size(); ++q) number[own[q]] = cptr[i] + std::int64_t(q);
      for (std::int64_t e = e0; e < e1; ++e) cluster[e] = number[g.label[idx[e]]];
      for (std::ptrdiff_t c = 0; c < g.pieces; ++c) {
        const std::ptrdiff_t k = i * g.pieces + c;
        const std::uint8_t flag = g.flag[k];
        const double w = g.weight[c];
        std::int64_t count = 0, some = -1;  // clusters that the piece may land in
        const auto lands = [&](std::int64_t e) {
          maybe[e] += w;
          const std::int64_t q = cluster[e], at = g.label[idx[e]];
          if (seen[at] != k) seen[at] = k, some = q, ++count, c_maybe[q] += w;
        };
        bool one = !(flag & 1);
        if (flag & 1) lands(e_out);
        if (flag & 2) {
          sure[e_out] += w;
        } else {
          const std::int64_t *f = g.first + k * n, *l = g.last + k * n;
          for (std::ptrdiff_t d = 0; d < n; ++d) one = one && f[d] == l[d];
          visit_box(f, l, A, B, n, x, [&](std::int64_t at, const auto&) {
            lands(e0 + at);
            if (one) sure[e0 + at] += w;
          });
        }
        if (count == 1) c_sure[some] += w;
      }
    }
  });
}

}  // namespace ddma
