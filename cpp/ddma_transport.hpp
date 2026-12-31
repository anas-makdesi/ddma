// ddma_transport.hpp -- lowest mean of a value over the distributions that lie within a
// transport budget of an interval model (ddma.methods.wasserstein_abstraction).
//
// Pair k has a nominal set of distributions g on the states idx[ptr[k]..ptr[k+1]), with bounds
// lower <= g <= upper, and its mass may then be moved: moving mass m from state j to state i
// costs m * c(j, i), and the total cost is at most `budget` (Gracia, Boskos, Lahijanian, Laurenti
// and Mazo 2025, Def. 5.1). States 0..K-1 are boxes and state K is the complement of one box
// around them; c(j, i) is the Euclidean distance between the two sets to the power `order`.
//
// The lowest mean of V is a linear program. With a price mu >= 0 per unit of cost,
//
//   g(mu) = min_g sum_j g_j h_j(mu) - mu * budget,   h_j(mu) = min_i V[i] + mu c(j, i),
//
// is a lower bound on it, and the largest g(mu) is equal to it (their Thm. 6.9). mean_transport
// finds that largest value in finitely many steps: every mu gives a point (cost, mean) of the
// lower boundary of the reachable (cost, mean) pairs, and the next mu is the slope of the chord
// between the closest points on both sides of the budget.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "ddma_parallel.hpp"
#include "ddma_stochastic.hpp"

namespace ddma {

// Distances between K boxes (K, n) and the complement of the box [out_lo, out_hi] (state K).
struct BoxCosts {
  const double *lo, *hi, *out_lo, *out_hi;
  std::ptrdiff_t K, n;
  double order, slack;  // `slack`: gaps are read this much smaller (rounding)

  double power(double squared) const {
    if (order == 2.0) return squared;
    const double d = std::sqrt(squared);
    return order == 1.0 ? d : std::pow(d, order);
  }
  double operator()(std::int64_t j, std::int64_t i) const {
    if (i == j) return 0.0;
    if (i == K || j == K) {
      const std::int64_t q = (i == K) ? j : i;
      double gap = std::numeric_limits<double>::infinity();
      for (std::ptrdiff_t d = 0; d < n; ++d)
        gap = std::min(gap, std::min(lo[q * n + d] - out_lo[d], out_hi[d] - hi[q * n + d]));
      gap = std::max(gap - slack, 0.0);
      return power(gap * gap);
    }
    double s = 0.0;
    for (std::ptrdiff_t d = 0; d < n; ++d) {
      const double gap =
          std::max(std::max(lo[i * n + d] - hi[j * n + d], lo[j * n + d] - hi[i * n + d]) - slack, 0.0);
      s += gap * gap;
    }
    return power(s);
  }
};

// Where the mass of one source state goes, by price: the lower convex boundary of the points
// (cost, value) of all targets, from the lowest value to cost 0. Target k is the best one for
// prices from from[k] up to from[k+1].
struct Targets {
  std::vector<double> cost, value, from;
  std::vector<std::int64_t> state;

  void add(double c, double v, std::int64_t i) {
    // called with increasing v and strictly decreasing c
    double start = 0.0;
    while (!cost.empty()) {
      start = (v - value.back()) / (cost.back() - c);
      if (start > from.back()) break;
      cost.pop_back();
      value.pop_back();
      from.pop_back();
      state.pop_back();
      start = 0.0;
    }
    cost.push_back(c);
    value.push_back(v);
    from.push_back(start);
    state.push_back(i);
  }
  std::size_t best(double mu) const {
    return std::size_t(std::upper_bound(from.begin() + 1, from.end(), mu) - from.begin()) - 1;
  }
};

// by_value: the states in the order of V (lowest first). allowed: null, or one flag per state.
inline Targets targets_of(const BoxCosts& c, const double* V, const std::int64_t* by_value,
                          const char* allowed, std::int64_t j) {
  Targets t;
  double least = std::numeric_limits<double>::infinity();
  for (std::ptrdiff_t k = 0; k <= c.K && least > 0.0; ++k) {
    const std::int64_t i = by_value[k];
    if (allowed && !allowed[i]) continue;
    const double cost = c(j, i);
    if (cost < least) {
      t.add(cost, V[i], i);
      least = cost;
    }
  }
  return t;
}

constexpr int kRounds = 10000;       // of one search, which ends by itself (R-0128, item 3)
constexpr double kDropped = 1e-9;    // a rest of free mass up to this is read as rounding

// One nominal distribution with the best target for every state it uses.
struct Plan {
  double cost, mean;
  double size, value;  // means of |value| + mu * cost and of value + mu * cost, for `centre`
  std::vector<double> mass;
  std::vector<std::size_t> target;
};

// `free`: per pair of the model, 1 minus the sum of its lower bounds with rounding taken out
// (IntervalTransitions._free_mass); below 0 the row is divided by its sum.
//
// Lowest mean of V per pair. reach_ptr/reach_idx (or null): the states each pair may move mass
// to, which include its nominal successors. With `prob` and `state` (or null; 2 * row length per pair, starting at 2 * start[i]) also a
// distribution that attains it.
// The search ends when a new plan gains less than 1e-15 of max(1, value). With `centre` (null, or
// one number per pair) the mean is that of V - centre, and a gain of 1e-17 counts when V is the
// centre where the mass stays (R-0300, item 5): the gain is compared with the
// sizes of the terms, a move that pays its price only up to rounding is not made, and the result is
// the largest g(mu) minus what its rounding cannot exceed, so a lower bound on the lowest mean.
inline void mean_transport(const std::int64_t* ptr, const std::int64_t* idx, const double* lower,
                           const double* upper, const double* free, const BoxCosts& c,
                           double budget, const double* V,
                           const std::int64_t* by_value, const std::int64_t* reach_ptr,
                           const std::int64_t* reach_idx, const std::int64_t* pairs,
                           std::ptrdiff_t n, std::ptrdiff_t work, double* out,
                           const std::int64_t* start, double* prob, std::int64_t* state,
                           const double* centre = nullptr) {
  const bool relative = centre != nullptr;
  const std::ptrdiff_t N = c.K + 1;
  std::vector<Targets> shared;
  if (!reach_ptr) {  // the targets of a state are the same for every pair
    std::vector<char> used(N, 0);
    for (std::ptrdiff_t i = 0; i < n; ++i)
      for (std::int64_t e = ptr[pairs[i]]; e < ptr[pairs[i] + 1]; ++e) used[idx[e]] = 1;
    shared.resize(N);
    const std::ptrdiff_t block = 16;
    parallel_tasks((N + block - 1) / block, N * N, [&](std::ptrdiff_t b) {
      for (std::ptrdiff_t j = b * block; j < std::min(N, (b + 1) * block); ++j)
        if (used[j]) shared[j] = targets_of(c, V, by_value, nullptr, j);
    });
  }
  constexpr double eps = std::numeric_limits<double>::epsilon();
  constexpr double tiny = std::numeric_limits<double>::min();
  for_pairs(n, 16 * work, [&](std::ptrdiff_t a, std::ptrdiff_t b) {
    std::vector<Targets> own;
    std::vector<const Targets*> T;
    std::vector<char> allowed(reach_ptr ? N : 0, 0);
    std::vector<std::int64_t> order;
    std::vector<double> h;
    Plan low, high, next;  // cheapest plans: over the budget, within it, and the new one
    for (std::ptrdiff_t i = a; i < b; ++i) {
      const std::int64_t e0 = ptr[pairs[i]], m = ptr[pairs[i] + 1] - e0;
      T.resize(m);
      if (reach_ptr) {
        const std::int64_t r0 = reach_ptr[pairs[i]], r1 = reach_ptr[pairs[i] + 1];
        for (std::int64_t r = r0; r < r1; ++r) allowed[reach_idx[r]] = 1;
        own.resize(m);
        for (std::int64_t e = 0; e < m; ++e) {
          own[e] = targets_of(c, V, by_value, allowed.data(), idx[e0 + e]);
          T[e] = &own[e];
        }
        for (std::int64_t r = r0; r < r1; ++r) allowed[reach_idx[r]] = 0;
      } else {
        for (std::int64_t e = 0; e < m; ++e) T[e] = &shared[idx[e0 + e]];
      }
      const double about = centre ? centre[i] : 0.0;
      const double rest = free[pairs[i]], scale = 1.0 / (1.0 - std::min(rest, 0.0));
      h.resize(m);
      order.resize(m);
      // the best plan at the price mu (mu < 0: only moves that cost nothing)
      const auto plan = [&](double mu, Plan& p) {
        p.mass.assign(lower + e0, lower + e0 + m);
        p.target.resize(m);
        for (std::int64_t e = 0; e < m; ++e) {
          const std::size_t k = mu < 0.0 ? T[e]->cost.size() - 1 : T[e]->best(mu);
          p.target[e] = k;
          h[e] = (T[e]->value[k] - about) + (mu < 0.0 ? 0.0 : mu * T[e]->cost[k]);
          order[e] = e;
        }
        std::sort(order.begin(), order.end(), [&](std::int64_t x, std::int64_t y) {
          return h[x] < h[y] || (h[x] == h[y] && x < y);
        });
        double left = rest;
        if (rest < 0.0)
          for (double& x : p.mass) x *= scale;
        for (std::int64_t k = 0; k < m && left > 0.0; ++k) {
          const std::int64_t e = order[k];
          const double take = std::min(upper[e0 + e] - lower[e0 + e], left);
          p.mass[e] += take;
          left -= take;
        }
        if (left > 0.0) p.mass[order[0]] += left;
        p.cost = p.mean = p.size = p.value = 0.0;
        for (std::int64_t e = 0; e < m; ++e) {
          p.cost += p.mass[e] * T[e]->cost[p.target[e]];
          p.mean += p.mass[e] * (T[e]->value[p.target[e]] - about);
          p.size += p.mass[e] * (std::fabs(T[e]->value[p.target[e]] - about) +
                                 std::max(mu, 0.0) * T[e]->cost[p.target[e]]);
          const double term = p.mass[e] * h[e];
          p.value += term;
          // a gain too small for a double counts as the smallest normal number, not as 0
          if (relative && p.mass[e] > 0.0 && h[e] < 0.0 && term > -tiny) p.value -= tiny;
        }
      };
      // g at a price a little above mu, minus the rounding of the plan `p` for mu
      const auto below = [&](double mu, const Plan& p) {
        return p.value - (double(m) + 32.0) * eps * p.size - mu * budget * (1.0 + 32.0 * eps);
      };
      double share = 0.0;  // of `low` in the mix that uses the budget exactly
      plan(0.0, low);
      if (low.cost <= budget) {
        out[i] = relative ? below(0.0, low) : low.mean;
        share = 1.0;
      } else {
        plan(-1.0, high);
        out[i] = relative ? below(0.0, high) : high.mean;
        if (budget > 0.0) {
          double bound = relative ? below(0.0, low) : low.mean;  // g(0)
          int round = 0;
          for (; round < kRounds; ++round) {
            double mu = (high.mean - low.mean) / (low.cost - high.cost);
            if (!(mu > 0.0)) break;
            if (relative) mu *= 1.0 + 8.0 * eps;
            plan(mu, next);
            const double value = relative ? next.value : next.mean + mu * next.cost;
            bound = std::max(bound, relative ? below(mu, next) : value - mu * budget);
            const double chord = high.mean + mu * high.cost;
            const double size = relative ? next.size : std::fabs(chord) + 1.0;
            if (!(value < chord - 1e-15 * size)) break;
            if (next.cost > budget) {
              if (next.cost >= low.cost) break;
              std::swap(low, next);
            } else {
              if (next.cost <= high.cost && next.mean >= high.mean) break;
              std::swap(high, next);
            }
          }
          share = (budget - high.cost) / (low.cost - high.cost);
          out[i] = relative ? bound
                            : std::min(bound, high.mean + share * (low.mean - high.mean));
          // `bound` is a lower bound at any time, the mix of plans only after the search has ended
          if (round == kRounds && prob) out[i] = std::numeric_limits<double>::quiet_NaN();
        }
      }
      if (prob) {
        double* p = prob + 2 * start[i];
        std::int64_t* s = state + 2 * start[i];
        for (std::int64_t e = 0; e < m; ++e) {
          p[e] = share > 0.0 ? share * low.mass[e] : 0.0;
          s[e] = share > 0.0 ? T[e]->state[low.target[e]] : idx[e0 + e];
          p[m + e] = share < 1.0 ? (1.0 - share) * high.mass[e] : 0.0;
          s[m + e] = share < 1.0 ? T[e]->state[high.target[e]] : idx[e0 + e];
        }
      }
    }
  });
}

// Cheapest way to bring all the mass of a pair to the states t with label[t] == want[i]: the
// lowest mean, over the nominal set, of the cost to the nearest of them (infinite: there are
// none, or none that the pair may reach). A rest of at most kDropped of free mass that
// remains when the cheaper states are full is left out as rounding, which only makes the cost smaller.
inline void cost_to_label(const std::int64_t* ptr, const std::int64_t* idx, const double* lower,
                          const double* upper, const double* free, const BoxCosts& c,
                          const std::int64_t* label,
                          const std::int64_t* want, const std::int64_t* reach_ptr,
                          const std::int64_t* reach_idx, const std::int64_t* pairs,
                          std::ptrdiff_t n, double* out) {
  const std::ptrdiff_t N = c.K + 1;
  // the pairs and the states by label
  std::vector<std::int64_t> by(n), states(N);
  for (std::ptrdiff_t i = 0; i < n; ++i) by[i] = i;
  for (std::ptrdiff_t t = 0; t < N; ++t) states[t] = t;
  std::sort(by.begin(), by.end(), [&](std::int64_t x, std::int64_t y) {
    return want[x] < want[y] || (want[x] == want[y] && x < y);
  });
  std::sort(states.begin(), states.end(), [&](std::int64_t x, std::int64_t y) {
    return label[x] < label[y] || (label[x] == label[y] && x < y);
  });
  std::vector<std::ptrdiff_t> group{0};
  for (std::ptrdiff_t i = 1; i <= n; ++i)
    if (i == n || want[by[i]] != want[by[i - 1]]) group.push_back(i);
  constexpr double inf = std::numeric_limits<double>::infinity();
  // the costs of one pair, and the greedy fill
  const auto fill = [&](std::int64_t i, std::vector<double>& d, std::vector<std::int64_t>& order) {
    const std::int64_t e0 = ptr[pairs[i]], m = ptr[pairs[i] + 1] - e0;
    order.resize(m);
    double left = free[pairs[i]], sum = 0.0;
    for (std::int64_t e = 0; e < m; ++e) {
      order[e] = e;
      if (lower[e0 + e] > 0.0) sum += lower[e0 + e] * d[e];
    }
    std::sort(order.begin(), order.end(), [&](std::int64_t x, std::int64_t y) {
      return d[x] < d[y] || (d[x] == d[y] && x < y);
    });
    for (std::int64_t k = 0; k < m && left > kDropped; ++k) {
      const double take = std::min(upper[e0 + order[k]] - lower[e0 + order[k]], left);
      if (take > 0.0) sum += take * d[order[k]];
      left -= take;
    }
    out[i] = sum;
  };
  for (std::size_t g = 0; g + 1 < group.size(); ++g) {
    const std::ptrdiff_t a = group[g], b = group[g + 1];
    const std::int64_t w = want[by[a]];
    const auto less = [&](std::int64_t t, std::int64_t l) { return label[t] < l; };
    const auto s0 = std::lower_bound(states.begin(), states.end(), w, less) - states.begin();
    auto s1 = s0;
    while (s1 < N && label[states[s1]] == w) ++s1;
    const auto nearest = [&](std::int64_t j, const char* allowed) {
      if (label[j] == w) return 0.0;  // a nominal successor is always allowed
      double d = inf;
      for (auto k = s0; k < s1 && d > 0.0; ++k)
        if (!allowed || allowed[states[k]]) d = std::min(d, c(j, states[k]));
      return d;
    };
    std::vector<double> near;
    if (!reach_ptr) {
      std::vector<char> used(N, 0);
      std::ptrdiff_t count = 0;
      for (std::ptrdiff_t i = a; i < b; ++i)
        for (std::int64_t e = ptr[pairs[by[i]]]; e < ptr[pairs[by[i]] + 1]; ++e)
          if (!used[idx[e]]) used[idx[e]] = 1, ++count;
      near.assign(N, inf);
      const std::ptrdiff_t block = 64;
      parallel_tasks((N + block - 1) / block, count * (s1 - s0), [&](std::ptrdiff_t t) {
        for (std::ptrdiff_t j = t * block; j < std::min(N, (t + 1) * block); ++j)
          if (used[j]) near[j] = nearest(j, nullptr);
      });
    }
    for_pairs(b - a, (b - a) * 64, [&](std::ptrdiff_t from, std::ptrdiff_t to) {
      std::vector<double> d;
      std::vector<std::int64_t> order;
      std::vector<char> allowed(reach_ptr ? N : 0, 0);
      for (std::ptrdiff_t i = a + from; i < a + to; ++i) {
        const std::int64_t k = pairs[by[i]], e0 = ptr[k], m = ptr[k + 1] - e0;
        d.resize(m);
        if (reach_ptr) {
          for (std::int64_t r = reach_ptr[k]; r < reach_ptr[k + 1]; ++r) allowed[reach_idx[r]] = 1;
          for (std::int64_t e = 0; e < m; ++e) d[e] = nearest(idx[e0 + e], allowed.data());
          for (std::int64_t r = reach_ptr[k]; r < reach_ptr[k + 1]; ++r) allowed[reach_idx[r]] = 0;
        } else {
          for (std::int64_t e = 0; e < m; ++e) d[e] = near[idx[e0 + e]];
        }
        fill(by[i], d, order);
      }
    });
  }
}

}  // namespace ddma
