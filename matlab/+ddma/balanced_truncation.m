function bt = balanced_truncation(T, order)
%BALANCED_TRUNCATION Balanced truncation of a stable ddma.linear_system to ORDER states.
%   bt = ddma.balanced_truncation(T, k) (Tran et al. 2017 [tran2017order], Sec. 3.1,
%   continuous time; discrete time with the discrete Lyapunov equations). Square-root form:
%   with Gramian factors P = Lc Lc', Q = Lo Lo' and the SVD Lo' Lc = U S Z',
%   W = Lo U_k S_k^(-1/2), V = Lc Z_k S_k^(-1/2) (both n x k, W' V = I): the first k rows of
%   a balancing transformation H and the first k columns of its inverse, so the reduced
%   system A_r = W' A V, B_r = W' B, C_r = C V (feedthrough D kept) is the truncation of
%   [tran2017order] eq. (2) up to the signs of the states. In continuous time its Gramians
%   are both S_k [elementary; checked by the tests]; in discrete time stability of the
%   reduced system is not guaranteed a priori, so it is checked. Requires sigma_k > 0 and
%   sigma_k > sigma_(k+1) (numerically). The full system needs no full-rank Gramians.
%
%   bt is a struct: type 'balanced_truncation', concrete (T), reduced (a
%   ddma.linear_system with state space R^k, T's input space, output space and time),
%   order, hsv (all Hankel singular values, column), W, V, continuous, and handles
%   pairing(x0) (x_r(0) = W' x(0); a row or rows give rows, a column gives a column) and peak_error_bound(...)
%   (ddma.peak_error_bound(bt, ...)). ddma.as_abstraction(bt, ...) gives the abstraction
%   (approximate bisimulation, R-0030). Python ddma.reduction.balanced_truncation.
ddma.internal.bt_check_plain(T);
ct = strcmp(T.time.type, 'continuous_time');
A = T.A; B = T.B; C = T.C;
n = size(A, 1);
if ~(isscalar(order) && order == round(order) && order >= 1 && order < n)
    error('ddma:balanced_truncation', 'order must lie in 1..%d', n - 1);
end
k = double(order);
if ~ddma.internal.bt_stable(A, ct)
    error('ddma:balanced_truncation', 'the system is not asymptotically stable');
end
[P, Q, Lc, Lo] = ddma.internal.bt_gramians(A, B, C, ct);
[Uo, S, Zo] = svd(Lo' * Lc);
s = diag(S);
if ~(s(k) > s(1) * 1e-14)
    error('ddma:balanced_truncation', 'sigma_%d is numerically zero: choose a smaller order', k);
end
if s(k) - s(k + 1) <= 1e-12 * s(1)
    error('ddma:balanced_truncation', ['sigma_%d = sigma_%d (numerically): the truncation ' ...
        'is not unique; choose another order'], k, k + 1);
end
root = s(1:k)' .^ -0.5;
W = bsxfun(@times, Lo * Uo(:, 1:k), root);
V = bsxfun(@times, Lc * Zo(:, 1:k), root);
name = sprintf('(balanced truncation, k=%d)', k);
if ~isempty(T.name), name = [T.name, ' ', name]; end
Rk = ddma.box(-inf(1, k), inf(1, k));
reduced = ddma.linear_system(W' * A * V, W' * B, Rk, T.input_space, 'C', C * V, ...
    'D', T.D, 'time', T.time, 'output_space', T.output_space, 'name', name, ...
    'input_names', T.input_names);
if ~ddma.internal.bt_stable(reduced.A, ct)
    error('ddma:balanced_truncation', ['the reduced system is not stable (numerically); ' ...
        'try another order']);
end
bt = struct('type', 'balanced_truncation', 'concrete', T, 'reduced', reduced, ...
    'order', k, 'hsv', s, 'W', W, 'V', V, 'continuous', ct);
bt.full = struct('P', P, 'Q', Q, 'Lc', Lc, 'Lo', Lo, 'Uo', Uo, 's', s, 'Zo', Zo);
bt.pairing = @(x0) pair(x0, W);
b0 = bt;
bt.peak_error_bound = @(varargin) ddma.peak_error_bound(b0, varargin{:});
end

function xr = pair(x0, W)
if iscolumn(x0) && size(x0, 1) == size(W, 1) && size(W, 1) > 1
    xr = W' * x0;
else
    xr = x0 * W;
end
end
