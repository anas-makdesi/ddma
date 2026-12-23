// ddma_scaling.hpp -- smallest scale of a target set that a piece of a cell can reach.
//
// Samples (x, u, f(x, u)) of a system are grouped by target set. For the piece v of a cell and
// the sample s, taken at the state number x[s], the scale
//   max_p (gain[s, p] * need[x[s], v, p] + dist[s, p])
// is enough. For every target set and piece the kernel keeps the smallest scale and the first
// sample that attains it. The NumPy version in ddma/methods/sampled_target_abstraction.py uses the
// same operations, so both give the same bits; a piece is handled by one thread.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "ddma_parallel.hpp"

namespace ddma {

// best, arg: (n_targets, V), filled by the caller with infinity and -1
inline void smallest_scales(const std::int64_t* x, const std::int64_t* target, const double* gain,
                            const double* dist, std::ptrdiff_t S, const double* need,
                            std::ptrdiff_t V, std::ptrdiff_t n, double* best, std::int64_t* arg) {
  constexpr std::ptrdiff_t block = 8;  // pieces per task
  const std::ptrdiff_t tasks = (V + block - 1) / block;
  parallel_tasks(tasks, S * V * n, [&](std::ptrdiff_t t) {
    const std::ptrdiff_t v0 = t * block, v1 = std::min(V, v0 + block);
    for (std::ptrdiff_t s = 0; s < S; ++s) {
      const double* d = dist + s * n;
      const double* g = gain + s * n;
      const double* row = need + x[s] * V * n;
      double* b = best + target[s] * V;
      std::int64_t* a = arg + target[s] * V;
      for (std::ptrdiff_t v = v0; v < v1; ++v) {
        double m = g[0] * row[v * n] + d[0];
        for (std::ptrdiff_t p = 1; p < n; ++p) {
          const double c = g[p] * row[v * n + p] + d[p];
          m = c > m ? c : m;
        }
        if (m < b[v]) {
          b[v] = m;
          a[v] = s;
        }
      }
    }
  });
}

}  // namespace ddma
