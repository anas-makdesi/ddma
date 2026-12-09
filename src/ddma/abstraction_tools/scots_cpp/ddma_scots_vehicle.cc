// ddma_scots_vehicle: SCOTS v0.2's abstraction and reach-avoid controller of the vehicle of
// Reissig, Weber, Rungger (IEEE TAC 62(4), 2017), Sec. IX-A, the path-planning example of
// Rungger and Zamani (HSCC 2016), Sec. 4.1.
//
// Part of ddma (MIT licence); compiled against the SCOTS v0.2 headers by
// ddma.abstraction_tools.scots.build_drivers. Written for ddma from the papers' equations
// (vector field and growth bound of Sec. IX-A); obstacles and target are those of the SCOTS
// vehicle example (cells test their centre +- eta/2 + 1e-10 against the obstacles, and lie
// in the target when the whole cell does).
//
// usage: ddma_scots_vehicle OUT TAU OVERFLOW RK4 SLB(3) SUB(3) SETA(3) ILB(2) IUB(2) IETA(2)
//   OVERFLOW 1: obstacle cells passed to compute_gb as avoided cells (no transitions out of
//              them; the transitions into them stay);
//            0: abstraction on all cells, obstacles avoided in the game only ("SCOTS #1")
//   RK4      fixed Runge-Kutta steps per period for the centre successors
// writes OUT/{state_grid,input_grid,tf,controller,obstacles,target}.scs and prints
// "transitions: T", "winning: W", "t_abs: s", "t_syn: s".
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

using state_type = std::array<double, 3>;
using input_type = std::array<double, 2>;
using abs_type = scots::abs_type;

static double TAU = 0.3;
static int RK4_STEPS = 5;

// x' = f(x, u): Reissig et al. 2017, Sec. IX-A
static void rhs(state_type& dx, const state_type& x, const input_type& u) {
  const double alpha = std::atan(std::tan(u[1]) / 2.0);
  dx[0] = u[0] * std::cos(alpha + x[2]) / std::cos(alpha);
  dx[1] = u[0] * std::sin(alpha + x[2]) / std::cos(alpha);
  dx[2] = u[0] * std::tan(u[1]);
}

// classical fixed-step Runge-Kutta over one period
static void vehicle_post(state_type& x, const input_type& u) {
  const double h = TAU / RK4_STEPS;
  state_type k1, k2, k3, k4, y;
  for (int s = 0; s < RK4_STEPS; s++) {
    rhs(k1, x, u);
    for (int i = 0; i < 3; i++) y[i] = x[i] + h / 2 * k1[i];
    rhs(k2, y, u);
    for (int i = 0; i < 3; i++) y[i] = x[i] + h / 2 * k2[i];
    rhs(k3, y, u);
    for (int i = 0; i < 3; i++) y[i] = x[i] + h * k3[i];
    rhs(k4, y, u);
    for (int i = 0; i < 3; i++) x[i] += h / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
  }
}

// growth bound of Sec. IX-A: beta(r, u) = r + r3 L13(u) (tau, tau, 0),
// L13(u) = |u1| sqrt(tan(u2)^2 / 4 + 1) (Thm. VIII.5 with L(u) nonzero only in (1,3), (2,3))
static void radius_post(state_type& r, const state_type&, const input_type& u) {
  const double c = std::abs(u[0]) * std::sqrt(std::tan(u[1]) * std::tan(u[1]) / 4.0 + 1);
  r[0] = r[0] + c * r[2] * TAU;
  r[1] = r[1] + c * r[2] * TAU;
}

static const double H[15][4] = {
    {1, 1.2, 0, 9},       {2.2, 2.4, 0, 5},     {2.2, 2.4, 6, 10},   {3.4, 3.6, 0, 9},
    {4.6, 4.8, 1, 10},    {5.8, 6, 0, 6},       {5.8, 6, 7, 10},     {7, 7.2, 1, 10},
    {8.2, 8.4, 0, 8.5},   {8.4, 9.3, 8.3, 8.5}, {9.3, 10, 7.1, 7.3}, {8.4, 9.3, 5.9, 6.1},
    {9.3, 10, 4.7, 4.9},  {8.4, 9.3, 3.5, 3.7}, {9.3, 10, 2.3, 2.5}};

static void write_ids(const std::string& file, const std::string& name,
                      const std::vector<abs_type>& ids) {
  scots::FileWriter w(file);
  if (!w.create()) throw std::runtime_error("cannot write " + file);
  w.add_VERSION();
  w.add_TYPE("DDMASET");
  w.add_VECTOR(name, ids);
  w.close();
}

int main(int argc, char** argv) {
  if (argc != 1 + 4 + 9 + 6) {
    std::cerr << "usage: ddma_scots_vehicle OUT TAU OVERFLOW RK4 SLB(3) SUB(3) SETA(3) "
                 "ILB(2) IUB(2) IETA(2)\n";
    return 2;
  }
  try {
    const std::string out = argv[1];
    TAU = std::atof(argv[2]);
    const bool overflow = std::atoi(argv[3]) != 0;
    RK4_STEPS = std::atoi(argv[4]);
    state_type s_lb, s_ub, s_eta;
    input_type i_lb, i_ub, i_eta;
    int a = 5;
    for (int i = 0; i < 3; i++) s_lb[i] = std::atof(argv[a++]);
    for (int i = 0; i < 3; i++) s_ub[i] = std::atof(argv[a++]);
    for (int i = 0; i < 3; i++) s_eta[i] = std::atof(argv[a++]);
    for (int i = 0; i < 2; i++) i_lb[i] = std::atof(argv[a++]);
    for (int i = 0; i < 2; i++) i_ub[i] = std::atof(argv[a++]);
    for (int i = 0; i < 2; i++) i_eta[i] = std::atof(argv[a++]);

    scots::UniformGrid ss(3, s_lb, s_ub, s_eta);
    scots::UniformGrid is(2, i_lb, i_ub, i_eta);

    auto avoid = [&ss, &s_eta](const abs_type& idx) {
      state_type x;
      ss.itox(idx, x);
      const double c1 = s_eta[0] / 2.0 + 1e-10, c2 = s_eta[1] / 2.0 + 1e-10;
      for (int i = 0; i < 15; i++)
        if ((H[i][0] - c1) <= x[0] && x[0] <= (H[i][1] + c1) && (H[i][2] - c2) <= x[1] &&
            x[1] <= (H[i][3] + c2))
          return true;
      return false;
    };
    auto target = [&ss, &s_eta](const abs_type& idx) {
      state_type x;
      ss.itox(idx, x);
      return 9 <= (x[0] - s_eta[0] / 2.0) && (x[0] + s_eta[0] / 2.0) <= 9.5 &&
             0 <= (x[1] - s_eta[1] / 2.0) && (x[1] + s_eta[1] / 2.0) <= 0.5;
    };
    auto no_avoid = [](const abs_type&) { return false; };

    std::vector<abs_type> obst_ids, target_ids;
    for (abs_type i = 0; i < ss.size(); i++) {
      if (avoid(i)) obst_ids.push_back(i);
      if (target(i)) target_ids.push_back(i);
    }
    write_ids(out + "/obstacles", "IDS", obst_ids);
    write_ids(out + "/target", "IDS", target_ids);
    scots::write_to_file(ss, out + "/state_grid");
    scots::write_to_file(is, out + "/input_grid");

    scots::TransitionFunction tf;
    scots::Abstraction<state_type, input_type> abs(ss, is);
    abs.verbose_off();
    auto t0 = std::chrono::steady_clock::now();
    if (overflow)
      abs.compute_gb(tf, vehicle_post, radius_post, avoid);
    else
      abs.compute_gb(tf, vehicle_post, radius_post, no_avoid);
    auto t1 = std::chrono::steady_clock::now();
    scots::WinningDomain win = scots::solve_reachability_game(tf, target, avoid);
    auto t2 = std::chrono::steady_clock::now();

    const abs_type n_win = win.get_size();
    scots::write_to_file(tf, out + "/tf");
    scots::write_to_file(scots::StaticController(ss, is, std::move(win)), out + "/controller");
    std::cout << "states: " << ss.size() << "\ninputs: " << is.size()
              << "\ntransitions: " << tf.get_no_transitions() << "\nwinning: " << n_win
              << "\nt_abs: " << std::chrono::duration<double>(t1 - t0).count()
              << "\nt_syn: " << std::chrono::duration<double>(t2 - t1).count() << "\n";
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
