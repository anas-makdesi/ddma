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
// block of cells. Piece c of pair i lands in the cells first..last (n axes); flag bit 1: it may
// miss the grid, bit 2: it surely does. The row of pair i holds the cells of the box
// whole_first..whole_last in order, then the outside if whole_flag has bit 1; row_flag bit 2: no
// cells at all. Along a periodic axis the numbers run on past the shape. ptr, cptr: where the rows of cells and of blocks start.
struct Landing {
  const std::int64_t *first, *last;  // (pairs, pieces, n)
  const std::uint8_t* flag;          // (pairs, pieces)
  const double* weight;              // (pieces,)
  const std::int64_t *whole_first, *whole_last;
  const std::uint8_t* whole_flag;
  const std::int64_t *shape, *block;
  std::ptrdiff_t pieces, n;
  const std::int64_t *ptr, *cptr;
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

inline void landing_weights(const Landing& g, std::ptrdiff_t pairs, std::int64_t* idx, double* sure,
                            double* maybe, std::int64_t* cluster, double* c_sure, double* c_maybe) {
  const std::ptrdiff_t n = g.n;
  for_pairs(pairs, pairs * g.pieces * 8, [&](std::ptrdiff_t i0, std::ptrdiff_t i1) {
    std::vector<std::int64_t> x(n), bf(n), bl(n), pf(n), pl(n);
    for (std::ptrdiff_t i = i0; i < i1; ++i) {
      const std::int64_t *A = g.whole_first + i * n, *B = g.whole_last + i * n;
      const std::int64_t e0 = g.ptr[i], q0 = g.cptr[i];
      const bool any = !(g.whole_flag[i] & 2);
      for (std::ptrdiff_t d = 0; d < n; ++d) bf[d] = A[d] / g.block[d], bl[d] = B[d] / g.block[d];
      if (any)
        visit_box(A, B, A, B, n, x, [&](std::int64_t at, const std::vector<std::int64_t>& y) {
          std::int64_t cell = 0, q = 0;
          for (std::ptrdiff_t d = 0; d < n; ++d) {
            cell = cell * g.shape[d] + y[d] % g.shape[d];
            q = q * (bl[d] - bf[d] + 1) + y[d] / g.block[d] - bf[d];
          }
          idx[e0 + at] = cell;
          cluster[e0 + at] = q0 + q;
        });
      const std::int64_t e_out = g.ptr[i + 1] - 1, q_out = g.cptr[i + 1] - 1;
      if (g.whole_flag[i] & 1) {
        std::int64_t K = 1;
        for (std::ptrdiff_t d = 0; d < n; ++d) K *= g.shape[d];
        idx[e_out] = K;
        cluster[e_out] = q_out;
      }
      for (std::ptrdiff_t c = 0; c < g.pieces; ++c) {
        const std::uint8_t flag = g.flag[i * g.pieces + c];
        const double w = g.weight[c];
        if (flag & 1) {
          maybe[e_out] += w, c_maybe[q_out] += w;
          if (flag & 2) {
            sure[e_out] += w, c_sure[q_out] += w;
            continue;
          }
        }
        const std::int64_t *f = g.first + (i * g.pieces + c) * n, *l = g.last + (i * g.pieces + c) * n;
        bool one = !(flag & 1), one_block = one;
        for (std::ptrdiff_t d = 0; d < n; ++d) {
          pf[d] = f[d] / g.block[d], pl[d] = l[d] / g.block[d];
          one = one && f[d] == l[d];
          one_block = one_block && pf[d] == pl[d];
        }
        visit_box(f, l, A, B, n, x, [&](std::int64_t at, const auto&) {
          maybe[e0 + at] += w;
          if (one) sure[e0 + at] += w;
        });
        visit_box(pf.data(), pl.data(), bf.data(), bl.data(), n, x,
                  [&](std::int64_t at, const auto&) {
                    c_maybe[q0 + at] += w;
                    if (one_block) c_sure[q0 + at] += w;
                  });
      }
    }
  });
}

}  // namespace ddma
