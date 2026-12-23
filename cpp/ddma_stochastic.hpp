// ddma_stochastic.hpp -- lowest and highest mean of a value over a set of distributions,
// for the finite stochastic models of ddma.core.finite_stochastic.
//
// A model stores, for every state-input pair k, the set of distributions of the next state.
// Given a value V[t] per state, each function below returns, for the requested pairs, the
// smallest or the largest mean of V over that set. One step of every finite-horizon solver
// is this computation.
//
// The sums are taken in stored order, exactly as the NumPy versions in finite_stochastic.py
// take them, so both give the same bits; a pair is computed by one thread, so the number of
// threads does not matter either.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "ddma_parallel.hpp"

namespace ddma {

constexpr std::ptrdiff_t kPairBlock = 256;  // pairs per task

// Run body(i) for i in [0, n) in blocks; `work` estimates the total number of terms.
template <class F>
inline void for_pairs(std::ptrdiff_t n, std::ptrdiff_t work, F body) {
  const std::ptrdiff_t tasks = (n + kPairBlock - 1) / kPairBlock;
  parallel_tasks(tasks, work, [&](std::ptrdiff_t t) {
    body(t * kPairBlock, std::min(n, (t + 1) * kPairBlock));
  });
}

// One distribution per pair: sum of prob * V over row k = pairs[i].
inline void mean_exact(const std::int64_t* ptr, const std::int64_t* idx, const double* prob,
                       const double* V, const std::int64_t* pairs, std::ptrdiff_t n,
                       std::ptrdiff_t work, double* out) {
  for_pairs(n, work, [&](std::ptrdiff_t a, std::ptrdiff_t b) {
    for (std::ptrdiff_t i = a; i < b; ++i) {
      double s = 0.0;
      for (std::int64_t e = ptr[pairs[i]]; e < ptr[pairs[i] + 1]; ++e) s += prob[e] * V[idx[e]];
      out[i] = s;
    }
  });
}

// Bounds per successor: every successor gets its lower bound, and the mass that is left goes
// to the successors in the order `rank` (best first for the side asked for), each up to its
// upper bound (order-maximizing distribution, Givan, Leach and Dean 2000). Row sums may miss
// 1 by rounding: missing mass goes to the first successor of the order, excess mass is taken
// from the last one, so the error never favours the caller. A row that holds a good part of the
// n_states states is read in the order of all states instead of being sorted; the terms are then
// added in the same order, so the result is the same.
inline void mean_interval(const std::int64_t* ptr, const std::int64_t* idx, const double* lower,
                          const double* upper, const double* V, const std::int64_t* rank,
                          std::ptrdiff_t n_states, const std::int64_t* pairs, std::ptrdiff_t n,
                          std::ptrdiff_t work, double* out) {
  std::vector<std::int64_t> state(n_states);  // the state of each rank
  for (std::ptrdiff_t t = 0; t < n_states; ++t) state[rank[t]] = t;
  for_pairs(n, work, [&](std::ptrdiff_t a, std::ptrdiff_t b) {
    std::vector<std::pair<std::int64_t, std::int64_t>> order;  // (rank, entry)
    std::vector<std::int64_t> entry;                           // per state, -1: not in the row
    for (std::ptrdiff_t i = a; i < b; ++i) {
      const std::int64_t e0 = ptr[pairs[i]], e1 = ptr[pairs[i] + 1];
      double s = 0.0, used = 0.0;
      if (8 * (e1 - e0) > n_states) {
        for (std::int64_t e = e0; e < e1; ++e) {
          s += lower[e] * V[idx[e]];
          used += lower[e];
        }
        double left = 1.0 - used;
        if (left != 0.0) {
          if (entry.empty()) entry.assign(n_states, -1);
          for (std::int64_t e = e0; e < e1; ++e) entry[idx[e]] = e;
          if (left < 0.0) {
            std::ptrdiff_t k = n_states - 1;
            while (entry[state[k]] < 0) --k;
            s += left * V[state[k]];
          } else {
            std::int64_t first = -1;
            for (std::ptrdiff_t k = 0; k < n_states && left > 0.0; ++k) {
              const std::int64_t e = entry[state[k]];
              if (e < 0) continue;
              if (first < 0) first = state[k];
              const double take = std::min(upper[e] - lower[e], left);
              s += take * V[state[k]];
              left -= take;
            }
            if (left > 0.0) s += left * V[first];
          }
          for (std::int64_t e = e0; e < e1; ++e) entry[idx[e]] = -1;
        }
        out[i] = s;
        continue;
      }
      order.clear();
      for (std::int64_t e = e0; e < e1; ++e) {
        s += lower[e] * V[idx[e]];
        used += lower[e];
        order.emplace_back(rank[idx[e]], e);
      }
      double left = 1.0 - used;
      if (left < 0.0) {
        const auto last = std::max_element(order.begin(), order.end());
        s += left * V[idx[last->second]];
      } else if (left > 0.0) {
        std::sort(order.begin(), order.end());
        for (const auto& o : order) {
          const std::int64_t e = o.second;
          const double take = std::min(upper[e] - lower[e], left);
          s += take * V[idx[e]];
          left -= take;
          if (left <= 0.0) break;
        }
        if (left > 0.0) s += left * V[idx[order.front().second]];
      }
      out[i] = s;
    }
  });
}

// Bounds per successor as in mean_interval, and then a share cut[k] of the probability may go
// anywhere: the lowest mean moves it from the successors with the largest V to the state with the
// smallest V. `rank` orders the states by V, `free` is 1 minus the sum of the lower bounds
// (negative by rounding: the bounds are scaled down). Schoen et al. 2024, eq. (13), for bounds.
inline void mean_overlap(const std::int64_t* ptr, const std::int64_t* idx, const double* lower,
                         const double* upper, const double* free, const double* cut,
                         const double* V, const std::int64_t* rank, std::ptrdiff_t n_states,
                         const std::int64_t* pairs, std::ptrdiff_t n, std::ptrdiff_t work,
                         double* out) {
  std::vector<std::int64_t> state(n_states);  // the state of each rank
  for (std::ptrdiff_t t = 0; t < n_states; ++t) state[rank[t]] = t;
  const double least = V[state[0]];
  for_pairs(n, work, [&](std::ptrdiff_t a, std::ptrdiff_t b) {
    std::vector<std::pair<std::int64_t, std::int64_t>> order;  // (rank, entry), best first
    std::vector<std::int64_t> entry(n_states, -1);             // per state, -1: not in the row
    std::vector<double> mass;
    for (std::ptrdiff_t i = a; i < b; ++i) {
      const std::int64_t k = pairs[i], e0 = ptr[k], e1 = ptr[k + 1];
      order.clear();
      if (8 * (e1 - e0) > n_states) {
        for (std::int64_t e = e0; e < e1; ++e) entry[idx[e]] = e;
        for (std::ptrdiff_t t = 0; t < n_states; ++t)
          if (entry[state[t]] >= 0) order.emplace_back(t, entry[state[t]]);
        for (std::int64_t e = e0; e < e1; ++e) entry[idx[e]] = -1;
      } else {
        for (std::int64_t e = e0; e < e1; ++e) order.emplace_back(rank[idx[e]], e);
        std::sort(order.begin(), order.end());
      }
      const double scale = 1.0 - std::min(free[k], 0.0);
      double left = free[k];
      mass.assign(order.size(), 0.0);
      for (std::size_t j = 0; j < order.size(); ++j) {
        const std::int64_t e = order[j].second;
        mass[j] = lower[e] / scale;
        if (left > 0.0) {
          const double take = std::min(upper[e] - lower[e], left);
          mass[j] += take;
          left -= take;
        }
      }
      if (left > 0.0) mass[0] += left;
      double s = 0.0, move = cut[k];
      for (std::size_t j = order.size(); j-- > 0;) {
        const double take = std::min(mass[j], move);
        move -= take;
        s += (mass[j] - take) * V[idx[order[j].second]] + take * least;
      }
      out[i] = s;
    }
  });
}

// Fixed probability per cluster of states, any landing inside it: sum over the clusters of
// probability times the smallest (largest) V in the cluster (Gracia and Lahijanian 2025,
// Thm. 5). Clusters of pair k: ptr[k]..ptr[k+1]; members of cluster c: mptr[c]..mptr[c+1].
inline void mean_clusters(const std::int64_t* ptr, const double* prob, const std::int64_t* mptr,
                          const std::int64_t* members, const double* V, bool highest,
                          const std::int64_t* pairs, std::ptrdiff_t n, std::ptrdiff_t work,
                          double* out) {
  for_pairs(n, work, [&](std::ptrdiff_t a, std::ptrdiff_t b) {
    for (std::ptrdiff_t i = a; i < b; ++i) {
      double s = 0.0;
      for (std::int64_t c = ptr[pairs[i]]; c < ptr[pairs[i] + 1]; ++c) {
        double v = V[members[mptr[c]]];
        for (std::int64_t e = mptr[c] + 1; e < mptr[c + 1]; ++e) {
          const double w = V[members[e]];
          v = highest ? std::max(v, w) : std::min(v, w);
        }
        s += prob[c] * v;
      }
      out[i] = s;
    }
  });
}

}  // namespace ddma
