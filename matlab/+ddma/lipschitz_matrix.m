function L = lipschitz_matrix(A_lo, A_hi)
%LIPSCHITZ_MATRIX The matrix L of Reissig, Weber, Rungger (TAC 2017), Thm. VIII.5.
%   L = ddma.lipschitz_matrix(A_lo, A_hi) from bounds A_lo <= df/dx <= A_hi (n x n) on the
%   Jacobian of the vector field in the state: L(i,i) = A_hi(i,i) and
%   L(i,j) = max(|A_lo(i,j)|, |A_hi(i,j)|) for i ~= j. The bounds must hold on a convex set
%   containing every solution from the cells over one sampling period. Same as the Python
%   ddma.symbolic.lipschitz_matrix.
if ~isequal(size(A_lo), size(A_hi)) || size(A_lo, 1) ~= size(A_lo, 2) || ndims(A_lo) ~= 2
    error('ddma:lipschitz_matrix', 'A_lo and A_hi must be square and of the same size');
end
if any(A_lo(:) > A_hi(:)) || any(isnan(A_lo(:))) || any(isnan(A_hi(:)))
    error('ddma:lipschitz_matrix', 'A_lo must not exceed A_hi');
end
L = max(abs(A_lo), abs(A_hi));
n = size(L, 1);
L(1:n+1:end) = diag(A_hi);
end
