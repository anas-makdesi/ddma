"""Controller synthesis on finite abstractions and games.

- :mod:`ddma.synthesis.controllers`: safety, reach-avoid, generalized Büchi and horizon
  controllers, and closed-loop simulation;
- :mod:`ddma.synthesis.optimal`: optimal control with proven upper bounds on the cost
  (Reissig and Rungger 2019);
- :mod:`ddma.synthesis.games`: two-player games with Emerson-Lei (Muller) conditions;
- :mod:`ddma.synthesis.omega`: omega-regular specifications through automaton products;
- :mod:`ddma.synthesis.ctl_star`: formulas of CTL* on finite graphs (some run, every run);
- :mod:`ddma.synthesis.emptiness`: is there a run that meets an Emerson-Lei condition;
- :mod:`ddma.synthesis.mean_cycle`: the cycle of smallest or largest average weight of a graph;
- :mod:`ddma.synthesis.stochastic`: the same goals on finite stochastic models: the best guaranteed
  probability;
- :mod:`ddma.synthesis.almost_sure`: the same goals met with probability 1, from the possible and
  the sure successors alone;
- :mod:`ddma.synthesis.random_goals`: these bounds for a system with random noise;
- :mod:`ddma.synthesis.noisy_readings`: controllers with a finite memory for random models that are
  seen only through noisy readings;
- :mod:`ddma.synthesis.noisy_systems`: such controllers for real systems, with a proven probability;
- :mod:`ddma.synthesis.pctl`: formulas of probabilistic computation tree logic (PCTL) on finite
  random models and on systems with random noise;
- :mod:`ddma.synthesis.ctl`: formulas of computation tree logic (CTL) on finite transition systems
  and, with the answers yes, no and undecided, on abstractions.

All read finite abstractions only through the finite transition-system contract
(:mod:`ddma.core.finite_model.finite`).
"""
