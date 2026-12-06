function c = scenario_confidence(n_scenarios, beta)
%SCENARIO_CONFIDENCE Proposition 9 (TAC): with probability >= 1 - beta, a fresh pair of
%   independent samples satisfies the bounds of ddma.estimate_derivative_bounds with
%   probability >= beta^(1 / n_scenarios). n_scenarios is N, the number of independent
%   pairs of step 2 (info.n_scenarios = floor(K''/2) of ddma.estimate_derivative_bounds),
%   not the number of pairs drawn. Campi and Garatti 2008, Thm. 2.4, with one decision
%   variable. Same as the Python scenario_confidence.
if n_scenarios < 1, error('ddma:scenario_confidence', 'n_scenarios must be at least 1'); end
c = beta ^ (1 / n_scenarios);
end
