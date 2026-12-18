// ddma_scots_abstract: SCOTS v0.2's own abstraction (Abstraction::compute_gb) and game
// (solve_reachability_game or solve_invariance_game) of a sampled continuous-time system
// whose vector field and growth bound ddma passes in a file. This is how a SCOTS user sets
// up a system (the SCOTS v0.2 examples "dcdc" and "vehicle"): the centre successor
// system_post is a fixed-step classical Runge-Kutta integration of x' = f(x, u) over the
// sampling period, and radius_post integrates the growth-bound ODE r' = L(u) r + w with the
// same scheme (Reissig, Weber, Rungger, IEEE TAC 62(4), 2017, Thm. VIII.5).
//
// Part of ddma (MIT licence); compiled against the SCOTS v0.2 headers by
// ddma.tools.abstraction.scots.build_drivers. SCOTS itself is not part of ddma.
//
// Vector fields, per SCOTS input id j (u_j its input point):
//   f(x, u_j) = F(x, u_j) + A_j x + b_j
// with F = 0 for KIND "affine" and F the vehicle of Reissig et al. 2017, Sec. IX-A, for KIND
// "vehicle" (the field of ddma_scots_vehicle). A_j, b_j, the growth matrices L_j and w come
// from the file, so the disturbance's centre is in b_j and its half-width in w.
//
// Coordinates. SCOTS's grid points are integer multiples of eta (UniformGrid). To put
// SCOTS's cells on any uniform grid, the driver runs SCOTS in shifted coordinates
// x_s = x - S_OFF (state) and u_s = u - I_OFF (input), so that grid point k of an axis is
// k * eta, and shifts back before evaluating f. In exact arithmetic shifting changes no cell
// and no transition (rounding of x - offset could move a box edge lying exactly on a cell face).
//
// usage:
//   ddma_scots_abstract abstract SPEC OUT   (names without .scs)
//     SPEC: type DDMASCOTS (members KIND, GAME "reach" | "safety" | "none", TAU, RK4_STEPS,
//           DIM_X, DIM_U, PASS_AVOID; vectors S_ETA, S_NUM, S_OFF, I_ETA, I_NUM, I_OFF,
//           SYS_A_MAT, SYS_B_VEC, GB_L_MAT, GB_W_VEC (per input id, row-major), and the
//           SCOTS state ids TARGET_IDS, AVOID_IDS or SAFE_IDS)
//     OUT:  folder; writes OUT/{state_grid,input_grid,tf,win}.scs and prints
//           "states", "inputs", "transitions", "winning", "t_abs", "t_syn"
//   ddma_scots_abstract post SPEC POINTS OUT
//     POINTS: type DDMAPOINTS, vectors X_PTS (real coordinates, row-major), U_IDS (SCOTS
//             input ids), R_PTS (start radii); OUT: X_POST and R_POST, as system_post and
//             radius_post compute them (for ddma's check of the vector field)
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

// SCOTS's headers rely on these being included first (newer compilers no longer pull them
// in through <vector> or <iostream>)
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>

#include "scots.hh"

constexpr int MAX_X = 6;  // largest state dimension (a grid in 7 dimensions is out of reach)
constexpr int MAX_U = 6;
using state_type = std::array<double, MAX_X>;
using input_type = std::array<double, MAX_U>;
using abs_type = scots::abs_type;

struct Spec {
  std::string kind, game;
  double tau = 0;
  int steps = 0, n = 0, m = 0, pass_avoid = 0;
  std::vector<double> s_eta, s_off, i_eta, i_off, A, b, L, w;
  std::vector<abs_type> s_num, i_num, i_nn, target, avoid, safe;
};

template <class T>
static void need(scots::FileReader& r, const std::string& name, std::vector<T>& v,
                 size_t size) {
  r.get_VECTOR(name, v);
  if (v.size() != size)
    throw std::runtime_error("vector " + name + ": expected " + std::to_string(size) +
                             " entries, got " + std::to_string(v.size()));
}

static Spec read_spec(const std::string& file) {
  Spec s;
  scots::FileReader r(file);
  if (!r.open()) throw std::runtime_error("cannot read " + file + ".scs");
  r.get_MEMBER("KIND", s.kind);
  r.get_MEMBER("GAME", s.game);
  r.get_MEMBER("TAU", s.tau);
  r.get_MEMBER("RK4_STEPS", s.steps);
  r.get_MEMBER("DIM_X", s.n);
  r.get_MEMBER("DIM_U", s.m);
  r.get_MEMBER("PASS_AVOID", s.pass_avoid);
  if (s.n < 1 || s.n > MAX_X || s.m < 1 || s.m > MAX_U)
    throw std::runtime_error("DIM_X must be in 1..6 and DIM_U in 1..6");
  if (!(s.tau > 0) || s.steps < 1) throw std::runtime_error("need TAU > 0 and RK4_STEPS >= 1");
  if (s.kind != "affine" && s.kind != "vehicle")
    throw std::runtime_error("KIND must be affine or vehicle, got '" + s.kind + "'");
  if (s.kind == "vehicle" && (s.n != 3 || s.m != 2))
    throw std::runtime_error("the vehicle has 3 states and 2 inputs");
  const size_t n = s.n, m = s.m;
  need(r, "S_ETA", s.s_eta, n);
  need(r, "S_NUM", s.s_num, n);
  need(r, "S_OFF", s.s_off, n);
  need(r, "I_ETA", s.i_eta, m);
  need(r, "I_NUM", s.i_num, m);
  need(r, "I_OFF", s.i_off, m);
  size_t M = 1;
  s.i_nn.resize(m);
  for (size_t k = 0; k < m; k++) {
    s.i_nn[k] = M;  // SCOTS ids: first coordinate fastest
    M *= s.i_num[k];
  }
  need(r, "SYS_A_MAT", s.A, M * n * n);
  need(r, "SYS_B_VEC", s.b, M * n);
  need(r, "GB_L_MAT", s.L, M * n * n);
  need(r, "GB_W_VEC", s.w, n);
  // an empty vector reads as "not found" (SCOTS returns 0 for both): treat as empty
  r.get_VECTOR("TARGET_IDS", s.target);
  r.get_VECTOR("AVOID_IDS", s.avoid);
  r.get_VECTOR("SAFE_IDS", s.safe);
  r.close();
  return s;
}

// SCOTS input id of the shifted input point u_s (k * eta per axis)
static abs_type input_id(const Spec& s, const input_type& u) {
  abs_type id = 0;
  for (int k = 0; k < s.m; k++) {
    const long long i = std::llround(u[k] / s.i_eta[k]);
    if (i < 0 || i >= static_cast<long long>(s.i_num[k]))
      throw std::runtime_error("input point outside the input grid");
    id += static_cast<abs_type>(i) * s.i_nn[k];
  }
  return id;
}

// vehicle of Reissig et al. 2017, Sec. IX-A (as in ddma_scots_vehicle)
static void vehicle(state_type& dx, const state_type& x, const input_type& u) {
  const double alpha = std::atan(std::tan(u[1]) / 2.0);
  dx[0] = u[0] * std::cos(alpha + x[2]) / std::cos(alpha);
  dx[1] = u[0] * std::sin(alpha + x[2]) / std::cos(alpha);
  dx[2] = u[0] * std::tan(u[1]);
}

// x' = f(x, u_j) in real coordinates (x real, u real, j its id)
static void rhs(const Spec& s, state_type& dx, const state_type& x, const input_type& u,
                abs_type j) {
  const int n = s.n;
  if (s.kind == "vehicle")
    vehicle(dx, x, u);
  else
    for (int i = 0; i < n; i++) dx[i] = 0.0;
  const double* A = &s.A[j * n * n];
  const double* b = &s.b[j * n];
  for (int i = 0; i < n; i++) {
    double v = b[i];
    for (int k = 0; k < n; k++) v += A[i * n + k] * x[k];
    dx[i] += v;
  }
}

// r' = L_j r + w
static void growth_rhs(const Spec& s, state_type& dr, const state_type& r, abs_type j) {
  const int n = s.n;
  const double* L = &s.L[j * n * n];
  for (int i = 0; i < n; i++) {
    double v = s.w[i];
    for (int k = 0; k < n; k++) v += L[i * n + k] * r[k];
    dr[i] = v;
  }
}

// classical fixed-step Runge-Kutta of y' = g(y) over tau (g writes dy)
template <class G>
static void rk4(const Spec& s, state_type& y, G g) {
  const int n = s.n;
  const double h = s.tau / s.steps;
  state_type k1{}, k2{}, k3{}, k4{}, z{};
  for (int st = 0; st < s.steps; st++) {
    g(k1, y);
    for (int i = 0; i < n; i++) z[i] = y[i] + h / 2 * k1[i];
    g(k2, z);
    for (int i = 0; i < n; i++) z[i] = y[i] + h / 2 * k2[i];
    g(k3, z);
    for (int i = 0; i < n; i++) z[i] = y[i] + h * k3[i];
    g(k4, z);
    for (int i = 0; i < n; i++) y[i] += h / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
  }
}

// system_post in real coordinates
static void post_real(const Spec& s, state_type& x, const input_type& u, abs_type j) {
  rk4(s, x, [&](state_type& dx, const state_type& y) { rhs(s, dx, y, u, j); });
}

static void radius_real(const Spec& s, state_type& r, abs_type j) {
  rk4(s, r, [&](state_type& dr, const state_type& y) { growth_rhs(s, dr, y, j); });
}

static std::vector<bool> to_mask(const std::vector<abs_type>& ids, abs_type n) {
  std::vector<bool> mask(n, false);
  for (abs_type i : ids) {
    if (i >= n) throw std::runtime_error("state id out of range in the specification");
    mask[i] = true;
  }
  return mask;
}

// grid with points k * eta, k = 0..num-1 (bounds a quarter step outside, so SCOTS's rounding
// heuristic gives exactly num points)
static scots::UniformGrid shifted_grid(int dim, const std::vector<double>& eta,
                                       const std::vector<abs_type>& num) {
  std::vector<double> lb(dim), ub(dim), e(dim);
  for (int k = 0; k < dim; k++) {
    e[k] = eta[k];
    lb[k] = -eta[k] / 4;
    ub[k] = (static_cast<double>(num[k]) - 1) * eta[k] + eta[k] / 4;
  }
  return scots::UniformGrid(dim, lb, ub, e);
}

static int abstract(const std::string& spec_file, const std::string& out) {
  const Spec s = read_spec(spec_file);
  const int n = s.n, m = s.m;
  scots::UniformGrid ss = shifted_grid(n, s.s_eta, s.s_num);
  scots::UniformGrid is = shifted_grid(m, s.i_eta, s.i_num);
  for (int k = 0; k < n; k++)
    if (ss.get_no_gp_per_dim()[k] != s.s_num[k])
      throw std::runtime_error("SCOTS's state grid has another number of points");
  for (int k = 0; k < m; k++)
    if (is.get_no_gp_per_dim()[k] != s.i_num[k])
      throw std::runtime_error("SCOTS's input grid has another number of points");
  scots::write_to_file(ss, out + "/state_grid");
  scots::write_to_file(is, out + "/input_grid");

  auto system_post = [&s, n, m](state_type& x, const input_type& u) {
    state_type xr{};
    input_type ur{};
    for (int i = 0; i < n; i++) xr[i] = x[i] + s.s_off[i];
    for (int i = 0; i < m; i++) ur[i] = u[i] + s.i_off[i];
    post_real(s, xr, ur, input_id(s, u));
    for (int i = 0; i < n; i++) x[i] = xr[i] - s.s_off[i];
  };
  auto radius_post = [&s](state_type& r, const state_type&, const input_type& u) {
    radius_real(s, r, input_id(s, u));
  };

  const abs_type N = ss.size();
  std::vector<bool> A = to_mask(s.avoid, N);
  auto in_avoid = [&A](const abs_type& i) { return static_cast<bool>(A[i]); };
  auto no_avoid = [](const abs_type&) { return false; };

  scots::TransitionFunction tf;
  scots::Abstraction<state_type, input_type> abs(ss, is);
  abs.verbose_off();
  auto t0 = std::chrono::steady_clock::now();
  if (s.pass_avoid)
    abs.compute_gb(tf, system_post, radius_post, in_avoid);
  else
    abs.compute_gb(tf, system_post, radius_post, no_avoid);
  auto t1 = std::chrono::steady_clock::now();
  scots::WinningDomain win;
  bool solved = true;
  if (s.game == "reach") {
    std::vector<bool> T = to_mask(s.target, N);
    auto in_target = [&T](const abs_type& i) { return static_cast<bool>(T[i]); };
    win = scots::solve_reachability_game(tf, in_target, in_avoid);
  } else if (s.game == "safety") {
    std::vector<bool> S = to_mask(s.safe, N);
    auto in_safe = [&S](const abs_type& i) { return static_cast<bool>(S[i]); };
    win = scots::solve_invariance_game(tf, in_safe);
  } else if (s.game == "none") {
    solved = false;
  } else {
    throw std::runtime_error("GAME must be reach, safety or none, got '" + s.game + "'");
  }
  auto t2 = std::chrono::steady_clock::now();
  scots::write_to_file(tf, out + "/tf");
  if (solved && !scots::write_to_file(win, out + "/win"))
    throw std::runtime_error("cannot write " + out + "/win.scs");
  std::cout << "states: " << N << "\ninputs: " << is.size()
            << "\ntransitions: " << tf.get_no_transitions()
            << "\nwinning: " << (solved ? win.get_size() : 0)
            << "\nt_abs: " << std::chrono::duration<double>(t1 - t0).count()
            << "\nt_syn: " << std::chrono::duration<double>(t2 - t1).count() << "\n";
  return 0;
}

static int post(const std::string& spec_file, const std::string& points,
                const std::string& out) {
  const Spec s = read_spec(spec_file);
  const int n = s.n, m = s.m;
  std::vector<double> X, R;
  std::vector<abs_type> U;
  {
    scots::FileReader r(points);
    if (!r.open()) throw std::runtime_error("cannot read " + points + ".scs");
    r.get_VECTOR("X_PTS", X);
    r.get_VECTOR("U_IDS", U);
    r.get_VECTOR("R_PTS", R);
    r.close();
  }
  const size_t K = U.size();
  if (X.size() != K * n || R.size() != K * n)
    throw std::runtime_error("X_PTS and R_PTS need DIM_X entries per input id");
  scots::UniformGrid is = shifted_grid(m, s.i_eta, s.i_num);
  std::vector<double> XP(K * n), RP(K * n);
  for (size_t p = 0; p < K; p++) {
    if (U[p] >= is.size()) throw std::runtime_error("input id out of range");
    input_type us{}, ur{};
    is.itox(U[p], us);
    for (int i = 0; i < m; i++) ur[i] = us[i] + s.i_off[i];
    state_type x{}, r{};
    for (int i = 0; i < n; i++) {
      x[i] = X[p * n + i];
      r[i] = R[p * n + i];
    }
    post_real(s, x, ur, U[p]);
    radius_real(s, r, U[p]);
    for (int i = 0; i < n; i++) {
      XP[p * n + i] = x[i];
      RP[p * n + i] = r[i];
    }
  }
  scots::FileWriter w(out);
  if (!w.create()) throw std::runtime_error("cannot write " + out + ".scs");
  w.add_VERSION();
  w.add_TYPE("DDMAPOINTS");
  w.add_VECTOR("X_POST", XP);
  w.add_VECTOR("R_POST", RP);
  w.close();
  return 0;
}

int main(int argc, char** argv) {
  try {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "abstract" && argc == 4) return abstract(argv[2], argv[3]);
    if (mode == "post" && argc == 5) return post(argv[2], argv[3], argv[4]);
    std::cerr << "usage: ddma_scots_abstract abstract SPEC OUT | post SPEC POINTS OUT\n";
    return 2;
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
