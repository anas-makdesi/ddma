function beta = lipschitz_growth_bound(L, tau, w_bar, r, u)
%LIPSCHITZ_GROWTH_BOUND Growth bound of Reissig, Weber, Rungger (TAC 2017), Thm. VIII.5.
%   beta = ddma.lipschitz_growth_bound(L, tau, w_bar, r, u) returns (as a row)
%       beta(r, u) = expm(L(u) tau) r + int_0^tau expm(L(u) s) w_bar ds
%   for the half-widths r (length n) and one input point u. L is an n x n matrix or a
%   function handle L(u); its off-diagonal entries must be nonnegative (they bound
%   |D_j f_i|; see ddma.lipschitz_matrix). w_bar: half-widths of W = [-w_bar, w_bar] ([] for
%   none). Both terms come from one matrix exponential of [L w_bar; 0 0] tau; the result is
%   widened by a relative 1e-9 against rounding. Same as the Python
%   ddma.symbolic.LipschitzGrowthBound (beta(r, u)).
if nargin < 5, u = []; end
if isa(L, 'function_handle'), L = L(u); end
n = size(L, 1);
if size(L, 2) ~= n || any(~isfinite(L(:)))
    error('ddma:lipschitz_growth_bound', 'L must be a finite square matrix');
end
off = L(~eye(n));
if any(off < 0)
    error('ddma:lipschitz_growth_bound', ...
          'the off-diagonal entries of L must be nonnegative (Thm. VIII.5)');
end
if ~(tau > 0), error('ddma:lipschitz_growth_bound', 'tau must be positive'); end
if isempty(w_bar), w_bar = zeros(n, 1); end
w_bar = w_bar(:);
if numel(w_bar) ~= n || any(w_bar < 0) || any(~isfinite(w_bar))
    error('ddma:lipschitz_growth_bound', 'w_bar must have n finite nonnegative entries');
end
r = r(:);
if any(r < 0), error('ddma:lipschitz_growth_bound', 'r must be nonnegative'); end
M = zeros(n + 1);
M(1:n, 1:n) = L;
M(1:n, n + 1) = w_bar;
E = expm(M * tau);
beta = ((max(E(1:n, 1:n), 0) * r + max(E(1:n, n + 1), 0)) * (1 + 1e-9))';
end
