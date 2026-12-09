// ddma_games.hpp -- header-only C++ solver for two-player games with Emerson-Lei (Muller)
// winning conditions: attractors and the recursive algorithm of McNaughton and Zielonka over
// the Zielonka tree. It is a port of ddma/games.py (attractor, solve_emerson_lei) and
// returns the same winning regions AND the same strategy edges: every choice is made in
// the same order as the Python reference (attractor rounds visit frontier vertices in
// increasing order and their in-edges in increasing edge id; the first edge found wins).
//
// Subgames are not copied. A subgame of the recursion at depth d is
//   vertices  {v : level[v] >= d}  (kept as a sorted list as well), and
//   edges     {e : both ends in the subgame and colours[e] is a subset of the node's colours},
// which is exactly the edge mask the Python code carries (see games._solve). Strategy
// writes of a recursive call are kept as a log of (vertex, edge) pairs; the caller merges
// the entries that fall into a region. This is the Python "copy, recurse, merge where
// the copy holds an edge" with less memory: the entries the copy did not change would be
// merged back unchanged.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "ddma_parallel.hpp"

namespace ddma {

// Arena in compressed rows. Vertex and edge ids are 32-bit (checked); colours are the
// condition's sets only (at most 20, see games.zielonka_tree), so 32 bits suffice. In- and
// out-rows list edges in increasing edge id; each entry carries the other end, the edge
// id and the colours together (one memory access per entry).
struct GameArena {
  using idx = std::int32_t;
  struct Adj {
    idx other;           // the other end of the edge
    idx eid;             // edge id
    std::uint32_t col;   // colours (restricted to the condition's sets)
  };
  std::int64_t n = 0, m = 0;
  std::vector<std::uint8_t> owner;
  std::vector<std::int64_t> out_ptr, in_ptr;
  std::vector<Adj> out, in;

  GameArena(std::int64_t n_, std::int64_t m_, const std::int8_t* owner_, const std::int64_t* src,
            const std::int64_t* dst, const std::uint64_t* colours, std::uint64_t used)
      : n(n_), m(m_), owner(n_) {
    if (n >= INT32_MAX || m >= INT32_MAX)
      throw std::invalid_argument("games with 2^31 or more vertices or edges are not supported");
    if (used >> 32) throw std::invalid_argument("colours above 31 are not supported");
    for (std::int64_t v = 0; v < n; ++v) owner[v] = std::uint8_t(owner_[v] != 0);
    for (std::int64_t e = 0; e < m; ++e)
      if (src[e] < 0 || src[e] >= n || dst[e] < 0 || dst[e] >= n)
        throw std::invalid_argument("edge endpoint out of range");
    csr(src, dst, colours, std::uint32_t(used), out_ptr, out);
    csr(dst, src, colours, std::uint32_t(used), in_ptr, in);
  }

 private:
  // Counting sort of the edges by key, in threads: thread t takes the t-th block of edge
  // ids, so within a row the edges stay in increasing id whatever the thread count.
  void csr(const std::int64_t* key, const std::int64_t* other, const std::uint64_t* colours,
           std::uint32_t used, std::vector<std::int64_t>& ptr, std::vector<Adj>& rows) {
    int T = num_threads();
    // per-thread counters cost T * n; use threads only where the edges dominate
    while (T > 1 && std::int64_t(T) * n > 4 * m) --T;
    if (m < (std::int64_t(1) << 16)) T = 1;
    std::vector<std::int32_t> cnt(std::size_t(T) * std::size_t(n), 0);
    auto block = [&](int t) { return m * t / T; };
#pragma omp parallel for num_threads(T) schedule(static, 1)
    for (int t = 0; t < T; ++t) {
      std::int32_t* c = cnt.data() + std::size_t(t) * n;
      for (std::int64_t e = block(t); e < block(t + 1); ++e) ++c[key[e]];
    }
    ptr.assign(n + 1, 0);
    for (std::int64_t v = 0; v < n; ++v) {
      std::int64_t off = ptr[v];
      for (int t = 0; t < T; ++t) {
        std::int32_t& c = cnt[std::size_t(t) * n + v];
        const std::int32_t k = c;
        c = std::int32_t(off);  // becomes the write position of thread t in row v
        off += k;
      }
      ptr[v + 1] = off;
    }
    rows.resize(m);
#pragma omp parallel for num_threads(T) schedule(static, 1)
    for (int t = 0; t < T; ++t) {
      std::int32_t* c = cnt.data() + std::size_t(t) * n;
      for (std::int64_t e = block(t); e < block(t + 1); ++e)
        rows[c[key[e]]++] = Adj{idx(other[e]), idx(e), std::uint32_t(colours[e]) & used};
    }
  }
};

// Zielonka tree, flattened: children of node k are child_idx[child_ptr[k]:child_ptr[k+1]].
struct ZTree {
  const std::uint64_t* colours;
  const std::int8_t* winner;
  const std::int64_t* child_ptr;
  const std::int64_t* child_idx;
};

using StratLog = std::vector<std::pair<std::int32_t, std::int32_t>>;  // (vertex, edge)

class EmersonLeiSolver {
 public:
  using idx = GameArena::idx;
  using List = std::vector<idx>;

  EmersonLeiSolver(const GameArena& a, const ZTree& t)
      : A(a), T(t), vs(a.n) {
    for (std::int64_t v = 0; v < a.n; ++v) vs[v].owner = a.owner[v];
  }

  // win[v] = 0 or 1 (the winner); strat0/strat1[v] = edge of the strategy (or -1).
  void solve(std::int8_t* win, std::int64_t* strat0, std::int64_t* strat1) {
    const std::int64_t n = A.n;
    std::int64_t* strat[2] = {strat0, strat1};
    for (std::int64_t v = 0; v < n; ++v) {
      win[v] = -1;
      strat0[v] = strat1[v] = -1;
    }
    List V(n);
    for (std::int64_t v = 0; v < n; ++v) V[v] = idx(v);
    const std::uint32_t root_c = std::uint32_t(T.colours[0]);
    // blocked vertices lose for their owner (same order as games.solve_emerson_lei)
    for (int p = 0; p < 2; ++p) {
      List dead;
      for (idx v : V) {
        if (vs[v].owner != p) continue;
        bool any = false;
        for (std::int64_t k = A.out_ptr[v]; k < A.out_ptr[v + 1] && !any; ++k)
          any = out_in_sub(k, 0, root_c);
        if (!any) dead.push_back(v);
      }
      if (dead.empty()) continue;
      List attr;
      StratLog ch;
      attractor(0, root_c, 1 - p, dead, nullptr, 0, attr, ch);
      for (auto& pe : ch) strat[1 - p][pe.first] = pe.second;
      for (idx v : attr) {
        win[v] = std::int8_t(1 - p);
        vs[v].level = -1;
      }
      V = minus(V, attr);
    }
    StratLog log[2];
    List w_other;
    rec(0, 0, V, w_other, log);
    const int s = T.winner[0];
    for (idx v : V) win[v] = std::int8_t(s);
    for (idx v : w_other) win[v] = std::int8_t(1 - s);
    for (int p = 0; p < 2; ++p)
      for (auto& pe : log[p]) strat[p][pe.first] = pe.second;
  }

 private:
  enum : std::uint8_t { ATTR = 1, NEW = 2, REM = 4 };
  const GameArena& A;
  const ZTree& T;
  // per vertex, packed so that one cache line read serves the attractor's tests
  struct VState {
    std::int8_t level = 0;   // subgame depth (-1: decided before the recursion)
    std::uint8_t flags = 0;  // attractor flags ATTR, NEW, REM; ATTR doubles as a set mark
    std::uint8_t owner = 0;
    std::uint8_t pad = 0;
    std::int32_t rem = 0;    // opponent vertices: subgame out-edges not yet into the target
  };
  std::vector<VState> vs;
  List frontier, fresh, touched;

  bool out_in_sub(std::int64_t k, int d, std::uint32_t c) const {
    return vs[A.out[k].other].level >= d && (A.out[k].col & ~c) == 0;
  }

  // Attractor of `player` in the subgame at depth d with node colours c to the target
  // vertices tv (sorted, in the subgame), or, when V is given (tv empty), to the target
  // edges: the subgame edges out of V whose colours are not a subset of cc.
  // attr: attracted vertices (targets first, then round by round, each round sorted),
  // ch: (vertex, edge) choices of `player`'s non-target vertices, one per vertex.
  // Same result as games.attractor: there, round 1 visits the target edges (or the
  // in-edges of the target vertices) in increasing edge id and later rounds the in-edges
  // of the vertices attracted in the previous round, vertex by vertex in increasing order;
  // a vertex of `player` takes the first edge it is found by. For target edges this is its
  // target out-edge of smallest id, the first one in its out-row, so round 1 here walks
  // the out-rows. Target edges are not visited again in later rounds (they are "counted").
  void attractor(int d, std::uint32_t c, int player, const List& tv, const List* V,
                 std::uint32_t cc, List& attr, StratLog& ch) {
    attr.clear();
    ch.clear();
    touched.clear();
    fresh.clear();
    for (idx v : tv) {
      vs[v].flags |= ATTR;
      attr.push_back(v);
    }
    auto visit = [&](idx e, idx s) {
      std::uint8_t& f = vs[s].flags;
      if (f & (ATTR | NEW)) return;  // attracted already, or found earlier this round
      if (vs[s].owner == player) {
        f |= NEW;
        ch.emplace_back(s, e);
        fresh.push_back(s);
        return;
      }
      if (!(f & REM)) {
        std::int32_t k = 0;
        for (std::int64_t i = A.out_ptr[s]; i < A.out_ptr[s + 1]; ++i) k += out_in_sub(i, d, c);
        vs[s].rem = k;
        f |= REM;
        touched.push_back(s);
      }
      if (--vs[s].rem <= 0) {
        f |= NEW;
        fresh.push_back(s);
      }
    };
    // edges already visited as target edges are skipped later: colours outside cc
    std::uint32_t skip = ~std::uint32_t(0);
    if (V) {
      skip = ~cc;
      for (idx v : *V)
        for (std::int64_t i = A.out_ptr[v]; i < A.out_ptr[v + 1]; ++i)
          if ((A.out[i].col & skip) != 0 && out_in_sub(i, d, c)) visit(A.out[i].eid, v);
    } else {
      for (idx v : tv)
        for (std::int64_t k = A.in_ptr[v]; k < A.in_ptr[v + 1]; ++k)
          if (vs[A.in[k].other].level >= d && (A.in[k].col & ~c) == 0) visit(A.in[k].eid, A.in[k].other);
      skip = 0;
    }
    while (!fresh.empty()) {
      std::sort(fresh.begin(), fresh.end());
      for (idx v : fresh) {
        vs[v].flags = std::uint8_t((vs[v].flags & ~NEW) | ATTR);
        attr.push_back(v);
      }
      frontier.swap(fresh);
      fresh.clear();
      for (idx v : frontier)
        for (std::int64_t k = A.in_ptr[v]; k < A.in_ptr[v + 1]; ++k) {
          const GameArena::Adj& a = A.in[k];
          const idx s = a.other;
          const std::uint32_t col = a.col;
          if (vs[s].level < d || (col & ~c) != 0 || (col & skip) != 0) continue;
          visit(a.eid, s);
        }
    }
    for (idx v : touched) vs[v].flags &= std::uint8_t(~REM);
    for (idx v : attr) vs[v].flags &= std::uint8_t(~ATTR);
  }

  // sorted V minus the vertices of B (any order); keeps V's order
  List minus(const List& V, const List& B) {
    for (idx v : B) vs[v].flags |= ATTR;
    List out;
    out.reserve(V.size() >= B.size() ? V.size() - B.size() : 0);
    for (idx v : V)
      if (!(vs[v].flags & ATTR)) out.push_back(v);
    for (idx v : B) vs[v].flags &= std::uint8_t(~ATTR);
    return out;
  }

  // append the entries of `src` whose vertex is in region R to `dst`
  void merge(StratLog& dst, const StratLog& src, const List& R) {
    for (idx v : R) vs[v].flags |= ATTR;
    for (auto& pe : src)
      if (vs[pe.first].flags & ATTR) dst.push_back(pe);
    for (idx v : R) vs[v].flags &= std::uint8_t(~ATTR);
  }

  // Subgame at depth d (vertices V0, sorted; vs[v].level >= d exactly on V0), node k of the
  // tree. On return: w_other = region of the player who does not win node k; the winner
  // of node k wins V0 minus w_other. Strategy writes go to log[0], log[1], at most one
  // entry per vertex and player.
  void rec(int d, std::int64_t k, const List& V0, List& w_other, StratLog* log) {
    w_other.clear();
    if (V0.empty()) return;
    const int s = T.winner[k], o = 1 - s;
    const std::uint32_t c = std::uint32_t(T.colours[k]);
    const std::int64_t c0 = T.child_ptr[k], c1 = T.child_ptr[k + 1];
    if (c0 == c1) {  // leaf: every play of the subgame is won by s; any edge will do
      for (idx v : V0) {
        if (vs[v].owner != s) continue;
        for (std::int64_t i = A.out_ptr[v]; i < A.out_ptr[v + 1]; ++i)
          if (out_in_sub(i, d, c)) {
            log[s].emplace_back(v, A.out[i].eid);
            break;
          }
      }
      return;
    }
    List V(V0), t, sub_v, r_o, b, child_w;
    StratLog ch_t, ch_b, sub_log[2];
    // kept from the first child of the last round
    List t0, sub_v0;
    StratLog ch_t0, sub_log0[2];
    while (true) {
      bool progress = false;
      for (std::int64_t ci = c0; ci < c1; ++ci) {
        const std::int64_t child = T.child_idx[ci];
        const std::uint32_t cc = std::uint32_t(T.colours[child]);
        attractor(d, c, s, {}, &V, cc, t, ch_t);
        sub_v = minus(V, t);
        for (idx v : sub_v) vs[v].level = std::int8_t(d + 1);
        sub_log[0].clear();
        sub_log[1].clear();
        rec(d + 1, child, sub_v, child_w, sub_log);
        for (idx v : sub_v)
          if (vs[v].level > d) vs[v].level = std::int8_t(d);
        // the child's winner is o: o wins sub_v minus the child's w_other
        r_o = minus(sub_v, child_w);
        if (!r_o.empty()) {
          attractor(d, c, o, r_o, nullptr, 0, b, ch_b);
          merge(log[o], sub_log[o], r_o);
          for (auto& pe : ch_b) log[o].push_back(pe);  // choices lie outside the target r_o
          w_other.insert(w_other.end(), b.begin(), b.end());
          for (idx v : b) vs[v].level = std::int8_t(d - 1);
          V = minus(V, b);
          progress = true;
          break;
        }
        if (ci == c0) {
          t0.swap(t);
          ch_t0.swap(ch_t);
          sub_v0.swap(sub_v);
          sub_log0[0].swap(sub_log[0]);
          sub_log0[1].swap(sub_log[1]);
        }
      }
      if (!progress || V.empty()) break;
    }
    if (!V.empty()) {
      // s wins the rest: play the first child's strategy inside, attract out of it outside
      merge(log[s], sub_log0[s], sub_v0);
      for (auto& pe : ch_t0) log[s].push_back(pe);  // choices lie in t0
    }
  }
};

}  // namespace ddma
