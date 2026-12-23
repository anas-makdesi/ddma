// ddma_product.hpp -- one coordinate of the lowest or highest mean over product-form
// distributions (ddma.methods.product_form; Mathiesen, Haesaert and Laurenti 2025, eq. (15)).
//
// The next state has several coordinates, each with an interval distribution on its slices. The
// mean is optimised from the last coordinate to the first. This header does one step: the values
// `W` of the next step hold one number per group and choice of slices up to this coordinate; the
// result holds one number per group of this step and choice of slices before it.
//
// The choices of a group form a box: per coordinate a range of slices [first, end) and,
// after it, the last slice (the outside of the grid) if `last` is set. The slices of this
// coordinate are the innermost index of `W`, so each distribution is applied to a contiguous
// block. The order of the slices by value is computed once per block and used by all groups that
// share the next step.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "ddma_parallel.hpp"

namespace ddma {

struct SliceBox {
  std::int64_t first, end, last;
  std::int64_t inner() const { return std::max<std::int64_t>(end - first, 0); }
  std::int64_t length() const { return inner() + last; }
  // position of a slice in the box (it must lie in it); `size` slices in all
  std::int64_t position(std::int64_t t, std::int64_t size) const {
    return t == size - 1 ? inner() : t - first;
  }
};

struct ProductStep {
  const double* W;                     // values of the next step
  const std::int64_t* next_offset;     // (N + 1)
  const SliceBox* next_box;            // (N, axes + 1): earlier coordinates, then this one
  std::int64_t n_next;
  const std::int64_t *row, *parent;    // (G): row of this coordinate, group of the next step
  const std::int64_t* offset;          // (G + 1)
  const SliceBox* box;                 // (G, axes)
  std::int64_t n_groups, axes;
  const std::int64_t *ptr, *idx;       // the rows of this coordinate
  const double *lower, *upper, *rest, *free;
  const double* total;                 // bounds the sum over the slices that are not listed
  std::int64_t size;                   // slices of this coordinate
  bool highest;
};

namespace detail {

// the slices of one block, best first; equal values in the order of the slices
inline void sort_block(const double* v, std::int64_t L, bool highest, std::int32_t* order) {
  for (std::int64_t k = 0; k < L; ++k) order[k] = std::int32_t(k);
  if (highest)
    std::sort(order, order + L, [v](std::int32_t a, std::int32_t b) {
      return v[a] > v[b] || (v[a] == v[b] && a < b);
    });
  else
    std::sort(order, order + L, [v](std::int32_t a, std::int32_t b) {
      return v[a] < v[b] || (v[a] == v[b] && a < b);
    });
}

}  // namespace detail

inline void product_step(const ProductStep& p, double* out) {
  // 1. sort every block
  std::vector<std::int64_t> length(p.n_next), first_block(p.n_next + 1, 0);
  for (std::int64_t g = 0; g < p.n_next; ++g) {
    length[g] = p.next_box[g * (p.axes + 1) + p.axes].length();
    const std::int64_t nodes = p.next_offset[g + 1] - p.next_offset[g];
    first_block[g + 1] = first_block[g] + (length[g] ? nodes / length[g] : 0);
  }
  const std::int64_t n_values = p.next_offset[p.n_next], n_blocks = first_block[p.n_next];
  std::vector<std::int32_t> order(n_values);
  constexpr std::int64_t kBlocks = 512;
  parallel_tasks((n_blocks + kBlocks - 1) / kBlocks, n_values * 8, [&](std::ptrdiff_t task) {
    const std::int64_t a = task * kBlocks, b = std::min(n_blocks, a + kBlocks);
    std::int64_t g = std::upper_bound(first_block.begin(), first_block.end(), a) -
                     first_block.begin() - 1;
    for (std::int64_t k = a; k < b; ++k) {
      while (k >= first_block[g + 1]) ++g;
      const std::int64_t at = p.next_offset[g] + (k - first_block[g]) * length[g];
      detail::sort_block(p.W + at, length[g], p.highest, order.data() + at);
    }
  });

  // 2. apply the rows; a task is a range of nodes, so that one large group is shared too
  const std::int64_t n_nodes = p.offset[p.n_groups];
  constexpr std::int64_t kNodes = 2048;
  const std::int64_t entries = p.ptr[1] ? p.ptr[1] : 1;
  parallel_tasks((n_nodes + kNodes - 1) / kNodes, n_nodes * (entries + 8), [&](std::ptrdiff_t task) {
    const std::int64_t begin = task * kNodes, stop = std::min(n_nodes, begin + kNodes);
    std::int64_t g = std::upper_bound(p.offset, p.offset + p.n_groups + 1, begin) - p.offset - 1;
    std::vector<double> gap(p.size);
    std::vector<char> used(p.size), listed(p.size);
    std::vector<std::int64_t> at(p.size), digit(p.axes);
    for (std::int64_t node = begin; node < stop;) {
      while (node >= p.offset[g + 1]) ++g;
      const std::int64_t group_stop = std::min(stop, p.offset[g + 1]);
      const std::int64_t r = p.row[g], q = p.parent[g];
      const SliceBox* child = p.box + g * p.axes;
      const SliceBox* next = p.next_box + q * (p.axes + 1);
      const SliceBox& mine = next[p.axes];
      const std::int64_t L = mine.length(), e0 = p.ptr[r], e1 = p.ptr[r + 1];
      std::fill_n(gap.begin(), L, p.rest[r]);
      std::fill_n(used.begin(), L, char(p.rest[r] > 0));
      std::fill_n(listed.begin(), L, char(0));
      for (std::int64_t e = e0; e < e1; ++e) {
        at[e - e0] = -1;
        if (!(p.upper[e] > 0)) {  // listed as impossible; it may lie outside the box
          const std::int64_t t = p.idx[e];
          if (t == p.size - 1 ? !mine.last : (t < mine.first || t >= mine.end)) continue;
        }
        at[e - e0] = mine.position(p.idx[e], p.size);
        gap[at[e - e0]] = p.upper[e] - p.lower[e];
        used[at[e - e0]] = p.upper[e] > 0;
        listed[at[e - e0]] = 1;
      }
      // the slices of the first node of this range
      std::int64_t left = node - p.offset[g];
      for (std::int64_t j = p.axes - 1; j >= 0; --j) {
        const std::int64_t len = child[j].length();
        digit[j] = left % len;
        left /= len;
      }
      for (; node < group_stop; ++node) {
        std::int64_t block = 0;
        for (std::int64_t j = 0; j < p.axes; ++j) {
          const std::int64_t inner = child[j].inner();
          const std::int64_t pos =
              digit[j] < inner ? child[j].first + digit[j] - next[j].first : next[j].inner();
          block = block * next[j].length() + pos;
        }
        const std::int64_t base = p.next_offset[q] + block * L;
        const double* v = p.W + base;
        const std::int32_t* o = order.data() + base;
        double s = 0.0, free = p.free[r];
        for (std::int64_t e = e0; e < e1; ++e)
          if (at[e - e0] >= 0) s += p.lower[e] * v[at[e - e0]];
        if (free > 0) {
          std::int64_t best = -1;
          double others = p.total[r];
          for (std::int64_t k = 0; k < L && free > 0; ++k) {
            const std::int32_t t = o[k];
            if (!used[t]) continue;
            if (best < 0) best = t;
            double take = std::min(gap[t], free);
            if (!listed[t]) {
              take = std::min(take, others);
              others -= take;
            }
            s += take * v[t];
            free -= take;
          }
          if (free > 0 && best >= 0) s += free * v[best];
        } else if (free < 0) {  // an excess by rounding is taken from the worst slice
          std::int64_t k = L - 1;
          while (k > 0 && !used[o[k]]) --k;
          s += free * v[o[k]];
        }
        out[node] = s;
        for (std::int64_t j = p.axes - 1; j >= 0; --j) {
          if (++digit[j] < child[j].length()) break;
          digit[j] = 0;
        }
      }
    }
  });
}

}  // namespace ddma
