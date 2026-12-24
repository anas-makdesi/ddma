// ddma_diagrams.hpp -- reduced ordered binary decision diagrams (ddma.numerics.decision_diagrams).
//
// A diagram stores a Boolean function of variables 0, 1, 2, ... (in this order from the root) as
// a graph in which equal parts are kept once, so two functions are equal exactly when their node
// numbers are equal (Bryant 1986). Node 0 is false, node 1 is true; every other node n means
// "if variable var[n] then hi[n] else lo[n]".
//
// Nodes are only freed by collect(), which keeps everything reachable from a node with a
// reference (ref/unref). It is never called inside an operation: the caller holds references
// on its operands and calls collect() between operations.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ddma {

class Diagrams {
 public:
  using id = std::int32_t;

  explicit Diagrams(std::size_t max_nodes) : max_nodes_(max_nodes) {
    if (max_nodes < 2 || max_nodes > static_cast<std::size_t>(std::numeric_limits<id>::max()))
      throw std::invalid_argument("max_nodes must lie between 2 and 2^31 - 1");
    for (int k = 0; k < 2; ++k) {
      var_.push_back(kLeaf);
      lo_.push_back(k);
      hi_.push_back(k);
      next_.push_back(-1);
      refs_.push_back(1);
    }
    table_.assign(1u << 12, -1);
    cache_.assign(1u << 14, Entry{});
    alive_ = 2;
  }

  std::size_t size() const { return alive_; }
  void ref(id f) { ++refs_[check(f)]; }
  void unref(id f) {
    if (refs_[check(f)] <= 0) throw std::logic_error("node released more often than held");
    --refs_[f];
  }

  id variable(std::int32_t v) { return make(v, 0, 1); }

  // if f then g else h
  id ite(id f, id g, id h) {
    if (f == 1) return g;
    if (f == 0) return h;
    if (f == g) g = 1;
    if (f == h) h = 0;
    if (g == h) return g;
    if (g == 1 && h == 0) return f;
    id r;
    if (lookup(kIte, f, g, h, r)) return r;
    const std::int32_t v = std::min(var_[f], std::min(var_[g], var_[h]));
    const id a = ite(low(f, v), low(g, v), low(h, v));
    const id b = ite(high(f, v), high(g, v), high(h, v));
    r = make(v, a, b);
    store(kIte, f, g, h, r);
    return r;
  }

  // exists (variables of the conjunction `cube`): f and g
  id and_exists(id f, id g, id cube) {
    if (f == 0 || g == 0) return 0;
    if (f == 1 && g == 1) return 1;
    if (cube == 1) return ite(f, g, 0);
    if (f == 1 || f == g) std::swap(f, g), g = 1;
    if (g != 1 && f > g) std::swap(f, g);
    const std::int32_t v = std::min(var_[f], var_[g]);
    while (cube != 1 && var_[cube] < v) cube = hi_[cube];
    if (cube == 1) return ite(f, g, 0);
    id r;
    if (lookup(kAndExists, f, g, cube, r)) return r;
    if (var_[cube] == v) {
      const id rest = hi_[cube];
      r = and_exists(low(f, v), low(g, v), rest);
      if (r != 1) r = ite(r, 1, and_exists(high(f, v), high(g, v), rest));
    } else {
      const id a = and_exists(low(f, v), low(g, v), cube);
      const id b = and_exists(high(f, v), high(g, v), cube);
      r = make(v, a, b);
    }
    store(kAndExists, f, g, cube, r);
    return r;
  }

  // f with variable v replaced by variable to[v]
  id rename(id f, const std::vector<std::int32_t> &to) {
    std::unordered_map<id, id> done;
    return rename_step(f, to, done);
  }

  // The function of `vars` (ascending) with the 2^k values `t`; the first variable is the most
  // significant bit of the index.
  id from_table(const std::vector<std::int32_t> &vars, const std::uint8_t *t) {
    for (std::size_t k = 1; k < vars.size(); ++k)
      if (vars[k - 1] >= vars[k]) throw std::invalid_argument("vars must be ascending");
    std::vector<id> row(std::size_t(1) << vars.size());
    for (std::size_t i = 0; i < row.size(); ++i) row[i] = t[i] ? 1 : 0;
    for (std::size_t k = vars.size(); k-- > 0;)
      for (std::size_t i = 0; i < (std::size_t(1) << k); ++i)
        row[i] = make(vars[k], row[2 * i], row[2 * i + 1]);
    return row[0];
  }

  // Number of assignments of `vars` (ascending, containing the support) that satisfy f, as a
  // double: exact up to 2^53.
  double count(id f, const std::vector<std::int32_t> &vars) const {
    std::unordered_map<std::int32_t, std::size_t> place;
    for (std::size_t k = 0; k < vars.size(); ++k) place[vars[k]] = k;
    std::unordered_map<id, double> done;
    const auto rank = [&](id g) {
      if (g < 2) return vars.size();
      const auto it = place.find(var_[g]);
      if (it == place.end()) throw std::invalid_argument("vars misses a variable of the function");
      return it->second;
    };
    return count_step(check(f), rank, done) * power(rank(f));
  }

  void evaluate(id f, const std::uint8_t *x, std::ptrdiff_t rows, std::ptrdiff_t cols,
                std::uint8_t *out) const {
    check(f);
    for (std::ptrdiff_t i = 0; i < rows; ++i) {
      id g = f;
      while (g > 1) {
        if (var_[g] >= cols) throw std::invalid_argument("a variable of the function has no column");
        g = x[i * cols + var_[g]] ? hi_[g] : lo_[g];
      }
      out[i] = static_cast<std::uint8_t>(g);
    }
  }

  // Variables f depends on (ascending) and its number of nodes, the two leaves not counted.
  std::pair<std::vector<std::int32_t>, std::size_t> support(id f) const {
    std::vector<char> seen(var_.size(), 0);
    std::vector<id> stack{check(f)};
    std::vector<std::int32_t> vars;
    std::size_t n = 0;
    while (!stack.empty()) {
      const id g = stack.back();
      stack.pop_back();
      if (g < 2 || seen[g]) continue;
      seen[g] = 1;
      ++n;
      vars.push_back(var_[g]);
      stack.push_back(lo_[g]);
      stack.push_back(hi_[g]);
    }
    std::sort(vars.begin(), vars.end());
    vars.erase(std::unique(vars.begin(), vars.end()), vars.end());
    return {vars, n};
  }

  // All inner nodes as rows (id, variable, low, high, references), the deepest variables first,
  // so that both children of a node come before it.
  std::vector<std::array<std::int32_t, 5>> dump() const {
    std::vector<std::array<std::int32_t, 5>> out;
    for (std::size_t n = 2; n < var_.size(); ++n)
      if (var_[n] != kFree) out.push_back({static_cast<id>(n), var_[n], lo_[n], hi_[n], refs_[n]});
    std::stable_sort(out.begin(), out.end(), [](const auto &a, const auto &b) { return a[1] > b[1]; });
    return out;
  }
  // The node (v, a, b) of a graph written by dump(); a and b are nodes of this store.
  id node(std::int32_t v, id a, id b) {
    if (v < 0 || var_[check(a)] <= v || var_[check(b)] <= v)
      throw std::invalid_argument("the children of a node must depend on later variables");
    return make(v, a, b);
  }

  // Free every node that no referenced node needs.
  void collect() {
    std::vector<char> live(var_.size(), 0);
    std::vector<id> stack;
    for (std::size_t n = 0; n < var_.size(); ++n)
      if (var_[n] != kFree && refs_[n] > 0) stack.push_back(static_cast<id>(n));
    while (!stack.empty()) {
      const id g = stack.back();
      stack.pop_back();
      if (live[g]) continue;
      live[g] = 1;
      if (g > 1) {
        stack.push_back(lo_[g]);
        stack.push_back(hi_[g]);
      }
    }
    free_.clear();
    alive_ = 0;
    for (std::size_t n = 0; n < var_.size(); ++n) {
      if (live[n]) {
        ++alive_;
      } else {
        var_[n] = kFree;
        free_.push_back(static_cast<id>(n));
      }
    }
    rehash(table_.size());
    std::fill(cache_.begin(), cache_.end(), Entry{});
  }

 private:
  static constexpr std::int32_t kLeaf = std::numeric_limits<std::int32_t>::max();
  static constexpr std::int32_t kFree = -1;
  enum Op : std::int32_t { kNone, kIte, kAndExists };
  struct Entry {
    std::int32_t op = kNone;
    id a = 0, b = 0, c = 0, r = 0;
  };

  std::vector<std::int32_t> var_, refs_;
  std::vector<id> lo_, hi_, next_, table_, free_;
  std::vector<Entry> cache_;
  std::size_t max_nodes_, alive_;

  id check(id f) const {
    if (f < 0 || static_cast<std::size_t>(f) >= var_.size() || var_[f] == kFree)
      throw std::invalid_argument("not a node");
    return f;
  }
  static double power(std::size_t k) {
    double p = 1.0;
    while (k-- > 0) p *= 2.0;
    return p;
  }
  static std::size_t mix(std::uint64_t a, std::uint64_t b, std::uint64_t c) {
    std::uint64_t h = a * 0x9E3779B97F4A7C15ull ^ (b * 0xC2B2AE3D27D4EB4Full + 0x165667B19E3779F9ull);
    h ^= h >> 29;
    h = (h + c) * 0xBF58476D1CE4E5B9ull;
    return static_cast<std::size_t>(h ^ (h >> 32));
  }
  id low(id f, std::int32_t v) const { return var_[f] == v ? lo_[f] : f; }
  id high(id f, std::int32_t v) const { return var_[f] == v ? hi_[f] : f; }

  bool lookup(Op op, id a, id b, id c, id &r) const {
    const Entry &e = cache_[mix(a, b, c + 0x100000000ull * op) & (cache_.size() - 1)];
    if (e.op != op || e.a != a || e.b != b || e.c != c) return false;
    r = e.r;
    return true;
  }
  void store(Op op, id a, id b, id c, id r) {
    cache_[mix(a, b, c + 0x100000000ull * op) & (cache_.size() - 1)] = Entry{op, a, b, c, r};
  }
  std::size_t slot(std::int32_t v, id a, id b) const { return mix(a, b, v) & (table_.size() - 1); }

  void rehash(std::size_t size) {
    table_.assign(size, -1);
    for (std::size_t n = 2; n < var_.size(); ++n) {
      if (var_[n] == kFree) continue;
      const std::size_t s = slot(var_[n], lo_[n], hi_[n]);
      next_[n] = table_[s];
      table_[s] = static_cast<id>(n);
    }
  }

  id make(std::int32_t v, id a, id b) {
    if (v < 0 || v == kLeaf) throw std::invalid_argument("variables are numbered from 0");
    if (a == b) return a;
    std::size_t s = slot(v, a, b);
    for (id n = table_[s]; n >= 0; n = next_[n])
      if (var_[n] == v && lo_[n] == a && hi_[n] == b) return n;
    if (alive_ >= max_nodes_) throw std::overflow_error("the decision diagrams need more than max_nodes nodes");
    if (alive_ > table_.size()) {
      rehash(2 * table_.size());
      if (cache_.size() < (std::size_t(1) << 22)) cache_.assign(2 * cache_.size(), Entry{});
      s = slot(v, a, b);
    }
    id n;
    if (!free_.empty()) {
      n = free_.back();
      free_.pop_back();
      var_[n] = v, lo_[n] = a, hi_[n] = b, refs_[n] = 0;
    } else {
      n = static_cast<id>(var_.size());
      var_.push_back(v);
      lo_.push_back(a);
      hi_.push_back(b);
      next_.push_back(-1);
      refs_.push_back(0);
    }
    next_[n] = table_[s];
    table_[s] = n;
    ++alive_;
    return n;
  }

  id rename_step(id f, const std::vector<std::int32_t> &to, std::unordered_map<id, id> &done) {
    if (f < 2) return f;
    const auto it = done.find(f);
    if (it != done.end()) return it->second;
    if (static_cast<std::size_t>(var_[f]) >= to.size())
      throw std::invalid_argument("a variable of the function has no new name");
    const std::int32_t v = to[var_[f]];
    const id a = rename_step(lo_[f], to, done), b = rename_step(hi_[f], to, done);
    const id r = ite(variable(v), b, a);
    done.emplace(f, r);
    return r;
  }

  template <class Rank>
  double count_step(id f, const Rank &rank, std::unordered_map<id, double> &done) const {
    if (f < 2) return f;
    const auto it = done.find(f);
    if (it != done.end()) return it->second;
    const std::size_t here = rank(f);
    const double r = count_step(lo_[f], rank, done) * power(rank(lo_[f]) - here - 1) +
                     count_step(hi_[f], rank, done) * power(rank(hi_[f]) - here - 1);
    done.emplace(f, r);
    return r;
  }
};

}  // namespace ddma
