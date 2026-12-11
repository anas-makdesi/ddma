// ddma_scots_solve: SCOTS v0.2's game solvers on a transition function given as a file.
//
// Part of ddma (MIT licence); compiled against the SCOTS v0.2 headers by
// ddma.abstraction_tools.scots.build_drivers. SCOTS itself is not part of ddma.
//
// usage: ddma_scots_solve TF SPEC OUT   (file names without the .scs extension)
//   TF    a SCOTS TRANSITIONFUNCTION file (scots::write_to_file(tf, ...) or ddma's writer)
//   SPEC  a file of type DDMASPEC: member GAME ("reach" or "safety") and the vectors
//         TARGET and AVOID (reach) or SAFE (safety) of SCOTS state ids
//   OUT   the winning domain, written by scots::write_to_file(WinningDomain, ...)
#include <chrono>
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

using abs_type = scots::abs_type;

static std::vector<bool> to_mask(const std::vector<abs_type>& ids, abs_type n) {
  std::vector<bool> mask(n, false);
  for (abs_type i : ids) {
    if (i >= n) throw std::runtime_error("state id out of range in the specification");
    mask[i] = true;
  }
  return mask;
}

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "usage: ddma_scots_solve TF SPEC OUT (names without .scs)\n";
    return 2;
  }
  try {
    scots::TransitionFunction tf;
    if (!scots::read_from_file(tf, argv[1])) {
      std::cerr << "cannot read the transition function " << argv[1] << ".scs\n";
      return 1;
    }
    const abs_type N = tf.m_no_states;
    std::string game;
    std::vector<abs_type> target, avoid, safe;
    {
      scots::FileReader reader(argv[2]);
      if (!reader.open()) {
        std::cerr << "cannot read the specification " << argv[2] << ".scs\n";
        return 1;
      }
      reader.get_MEMBER("GAME", game);
      // an empty vector reads as "not found" (SCOTS returns 0 for both): treat as empty
      reader.get_VECTOR("TARGET", target);
      reader.get_VECTOR("AVOID", avoid);
      reader.get_VECTOR("SAFE", safe);
      reader.close();
    }
    scots::WinningDomain win;
    auto t_start = std::chrono::steady_clock::now();
    if (game == "reach") {
      std::vector<bool> T = to_mask(target, N), A = to_mask(avoid, N);
      auto in_target = [&T](const abs_type& i) { return static_cast<bool>(T[i]); };
      auto in_avoid = [&A](const abs_type& i) { return static_cast<bool>(A[i]); };
      win = scots::solve_reachability_game(tf, in_target, in_avoid);
    } else if (game == "safety") {
      std::vector<bool> S = to_mask(safe, N);
      auto in_safe = [&S](const abs_type& i) { return static_cast<bool>(S[i]); };
      win = scots::solve_invariance_game(tf, in_safe);
    } else {
      std::cerr << "GAME must be reach or safety, got '" << game << "'\n";
      return 1;
    }
    double t_solve =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    if (!scots::write_to_file(win, argv[3])) {
      std::cerr << "cannot write " << argv[3] << ".scs\n";
      return 1;
    }
    std::cout << "states: " << N << "\ninputs: " << tf.m_no_inputs
              << "\ntransitions: " << tf.get_no_transitions()
              << "\nwinning: " << win.get_size() << "\nsolve_seconds: " << t_solve << "\n";
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
