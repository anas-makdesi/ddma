function X = lyap_solve(A, Q, continuous)
%LYAP_SOLVE Solve a Lyapunov equation by the Bartels-Stewart method (internal).
%   X = ddma.internal.lyap_solve(A, Q, true) solves A X + X A' + Q = 0 (continuous time);
%   X = ddma.internal.lyap_solve(A, Q, false) solves A X A' - X + Q = 0 (discrete time).
%   A complex Schur form A = U T U' reduces either equation to a triangular one, solved
%   column by column from the last (Bartels and Stewart 1972; the method behind scipy's
%   solve_continuous_lyapunov / solve_discrete_lyapunov, which the Python side uses).
%   No toolbox is needed. The result is symmetrised when Q is symmetric. Used by
%   ddma.balanced_truncation and ddma.peak_error_bound.
n = size(A, 1);
[U, T] = schur(complex(A), 'complex');
C = U' * Q * U;
Y = zeros(n);
I = eye(n);
for j = n:-1:1
    if j < n
        s = Y(:, j + 1:n) * conj(T(j, j + 1:n)).';
    else
        s = zeros(n, 1);
    end
    if continuous
        % T y_j + sum_{i >= j} y_i conj(T(j, i)) = -c_j
        Y(:, j) = (T + conj(T(j, j)) * I) \ (-C(:, j) - s);
    else
        % T (sum_{i >= j} y_i conj(T(j, i))) - y_j = -c_j
        Y(:, j) = (conj(T(j, j)) * T - I) \ (-C(:, j) - T * s);
    end
end
X = U * Y * U';
if isreal(A) && isreal(Q), X = real(X); end
if isequal(Q, Q'), X = (X + X') / 2; end
end
