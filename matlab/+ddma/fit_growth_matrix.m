function theta = fit_growth_matrix(X, Xp, w_bar, tau, varrho, d, theta_max)
%FIT_GROWTH_MATRIX Scenario program (13) of Ajeleye et al. 2023 for one cell and input.
%   theta = ddma.fit_growth_matrix(X, Xp, w_bar, tau, varrho, d, theta_max)
%   X, Xp: N x n data points and their observed sampled successors; w_bar: disturbance
%   bound (1 x n or scalar); tau: sampling time; varrho: bias (1 x n or scalar, see
%   ddma.bias_term); d (default 0); theta_max (default 1e6).
%   Minimises sum(Theta) over 0 <= Theta <= theta_max subject to, for every pair of data
%   points l <= l' (the pairs l = l' included),
%       |x'_l - x'_l'| + varrho <= Theta (max(|x_l - x_l'| - 2 d 1, 0) + w_bar tau).
%   d = 0 is the paper's program (Ajeleye, Lavaei and Zamani, L-CSS 2023, Eq. (13));
%   d > 0 (bias 'corrected') replaces |x_l - x_l'| by a lower bound over the two sub-cells
%   (new, unproven (R-0027), docs/methods/ajeleye2023.md). Row i of Theta appears only in row i of
%   the constraints, so the program is solved as n linear programs with n variables each
%   (derived in ddma, not stated in the paper), with linprog (MATLAB) or glpk (Octave).
%   After solving, each row is repaired so that the constraints hold as evaluated in
%   floating point (the solver meets them only up to its tolerance, the guarantee R-0027
%   needs them to hold): negative entries are set to zero, and a remaining violation v is
%   removed by adding v / (smallest row sum of the coefficients of the violated constraints)
%   to every entry of the row (an error if that fails).
%   Error 'ddma:fit_growth_matrix' if a row is infeasible (e.g. w_bar tau = 0 with
%   varrho > 0). Same as the Python ddma.growth_bound.fit_growth_matrix.
if nargin < 6 || isempty(d), d = 0; end
if nargin < 7 || isempty(theta_max), theta_max = 1e6; end
n = size(X, 2);
w_bar = w_bar(:)' .* ones(1, n);
varrho = varrho(:)' .* ones(1, n);
[i, j] = pairs(size(X, 1));
A = max(abs(X(i, :) - X(j, :)) - 2 * d, 0) + w_bar * tau;   % P x n
B = abs(Xp(i, :) - Xp(j, :)) + varrho;                      % P x n
theta = zeros(n, n);
a_sum = sum(A, 2);   % A (delta 1) = delta a_sum
for r = 1:n
    [x, ok] = ddma.internal.lp_solve(ones(n, 1), -A, -B(:, r), zeros(n, 1), ...
                                     theta_max * ones(n, 1));
    if ~ok
        error('ddma:fit_growth_matrix', 'scenario program infeasible for row %d', r);
    end
    row = max(x(:), 0);
    done = false;
    for it = 1:100   % repair: make the constraints hold as evaluated
        viol = B(:, r) - A * row;
        v = max(viol);
        if v <= 0, done = true; break; end
        s = min(a_sum(viol > 0));
        if s <= 0   % a violated constraint without coefficients cannot be repaired
            error('ddma:fit_growth_matrix', 'scenario program infeasible for row %d', r);
        end
        % at least a few units in the last place, so that the row really moves
        row = row + max(v / s * (1 + 1e-9), 4 * eps * max(row));
    end
    if ~done
        error('ddma:fit_growth_matrix', ...
              'could not make the constraints of row %d hold exactly', r);
    end
    theta(r, :) = row';
end
end

function [i, j] = pairs(N)
% all pairs l <= l' (1-based), in the order of numpy's triu_indices(N, 0)
[jj, ii] = meshgrid(1:N, 1:N);
m = ii' <= jj';
ii = ii'; jj = jj';
i = ii(m); j = jj(m);
end
