function A = estimated_bounds_assumptions(n_scenarios, beta, m, a_lo, a_hi, w)
%ESTIMATED_BOUNDS_ASSUMPTIONS Assumption records for bounds from estimate_derivative_bounds.
%   TAC 2024, Prop. 9: with probability >= 1 - beta a fresh pair of independent samples
%   satisfies the growth inequality (31) of the estimated bounds with probability
%   >= beta^(1/N), N = n_scenarios the number of independent step-2 pairs (info.n_scenarios
%   of ddma.estimate_derivative_bounds, not the number of pairs drawn); per output, so m
%   outputs give 1 - m*beta and a joint violation level zeta of at most m*(1 - beta^(1/N))
%   (union bound). Theory register: R-0008 (TAC 2024, Prop. 9); the extra pairs keep it
%   [elementary], since they can only raise w. Not a statement that the bounds hold everywhere: the record is
%   uncertified, so worst-case results built on it are conditional. Set
%   S.assumption_records = A before ddma.model_guarantee(S).
%   Python ddma.core.estimated_bounds_assumptions.
if n_scenarios < 1
    error('ddma:estimated_bounds_assumptions', 'n_scenarios must be at least 1');
end
A = {ddma.assumption('growth_inequality', 'statement', ...
    ['a fresh pair of independent samples satisfies the growth inequality (31) of the ' ...
     'estimated Jacobian and disturbance bounds'], 'origin', 'estimated', ...
    'parameters', struct('J_lo', a_lo, 'J_hi', a_hi, 'w', w, 'n_scenarios', n_scenarios, 'beta', beta), ...
    'certified', false, 'confidence', max(0, 1 - m * beta), ...
    'violation', min(1, m * (1 - beta ^ (1 / n_scenarios))), ...
    'source', ddma.citation('makdesi2024datadriven', 'Prop. 9'), ...
    'results', {'R-0008'})};
end
