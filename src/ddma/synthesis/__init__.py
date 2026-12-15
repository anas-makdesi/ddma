"""Controller synthesis on finite abstractions and games.

- :mod:`ddma.synthesis.controllers`: safety, reach-avoid, generalized Büchi and horizon
  controllers, and closed-loop simulation;
- :mod:`ddma.synthesis.optimal`: optimal control with proven upper bounds on the cost
  (Reissig and Rungger 2019);
- :mod:`ddma.synthesis.games`: two-player games with Emerson-Lei (Muller) conditions;
- :mod:`ddma.synthesis.omega`: omega-regular specifications through automaton products.

All read finite abstractions only through the finite transition-system contract
(:mod:`ddma.core.finite`).
"""
