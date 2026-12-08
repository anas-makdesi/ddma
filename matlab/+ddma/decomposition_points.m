function [alpha, hat] = decomposition_points(J_lo, J_hi, skip_diagonal)
%DECOMPOSITION_POINTS Evaluation points and shifts of a decomposition function (TIRA).
%   [alpha, hat] = ddma.decomposition_points(J_lo, J_hi, skip_diagonal) from elementwise
%   bounds [J_lo, J_hi] (n_out x n_in, or n_out x n_in x k): output i evaluates the map at
%   xi^i_j = x_hat_j where hat(i, j), else x_j, and adds alpha(i, j) (x_j - x_hat_j), with
%     alpha = max(0, -J_lo), x_j      when J_lo + J_hi >= 0 (or the entry is unbounded above);
%     alpha = max(0,  J_hi), x_hat_j  otherwise.
%   This is Meyer, Devonport and Arcak (HSCC 2019, TIRA) eqs. (6), (8); alpha is the shift
%   of the book (Meyer et al. 2021) App. A. The book's own rule (eqs. (4.3)-(4.6), (5.4))
%   picks the wrong point for a nonpositive entry that needs no shift (literature
%   erratum, see docs/methods/meyer2021interval.md). skip_diagonal (default false):
%   continuous time (Assumption 4.1 puts no condition on J_ii): alpha_ii = 0, x_i, and the
%   diagonal bounds may be infinite. An entry unbounded on both sides is refused. Same as
%   the Python ddma.interval_reachability.decomposition_points.
if nargin < 3, skip_diagonal = false; end
if ~isequal(size(J_lo), size(J_hi)) || any(J_lo(:) > J_hi(:))
    error('ddma:decomposition_points', 'J_lo and J_hi must have the same size with J_lo <= J_hi');
end
fin_lo = isfinite(J_lo); fin_hi = isfinite(J_hi);
centre_ok = fin_lo;
both = fin_lo & fin_hi;
s = J_lo + J_hi;
centre_ok(both) = s(both) >= 0;
lower = fin_lo & centre_ok;
upper = ~lower & fin_hi;
diag_mask = false(size(J_lo));
if skip_diagonal
    if size(J_lo, 1) ~= size(J_lo, 2)
        error('ddma:decomposition_points', 'skip_diagonal needs square bounds');
    end
    diag_mask = repmat(logical(eye(size(J_lo, 1))), [1, 1, size(J_lo, 3)]);
end
bad = ~(lower | upper) & ~diag_mask;
if any(bad(:))
    [i, j] = find(any(bad, 3), 1);
    error('ddma:decomposition_points', ['Jacobian entry (%d, %d) is unbounded on both ' ...
          'sides: no decomposition (Assumptions 4.1, 4.2, 5.1 need a one-sided bound)'], i, j);
end
alpha = zeros(size(J_lo));
alpha(lower) = max(0, -J_lo(lower));
alpha(upper) = max(0, J_hi(upper));
alpha(diag_mask) = 0;
hat = upper & ~diag_mask;
end
