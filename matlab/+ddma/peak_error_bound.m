function b = peak_error_bound(bt, varargin)
%PEAK_ERROR_BOUND A bound on |y_i(t) - y_r,i(t)| for every time, input and initial state.
%   b = ddma.peak_error_bound(bt, 'X0', X0, 'U', U, 'method', 'auto', 'rtol', 1e-9,
%   'max_steps', 1e6, 'constant', 'lam1992') for bt = ddma.balanced_truncation(T, k): epsilon (one entry per
%   output, row) with |y_i(t) - y_r,i(t)| <= epsilon_i for every time, every input with
%   values in the box U (shared by both systems) and every x(0) in the box X0 with
%   x_r(0) = W' x(0). X0 defaults to T's initial set (a bounded box), or {0} when T declares
%   none; U to T's input space (a box). Boxes: ddma.box or {lo, hi}.
%   method:
%   - 'exact_sum' (discrete time; the default there): with the error system
%     Ab = diag(A, A_r), Bb = (B; B_r), Cb = (C, -C_r), phi_i(t) = Cb_i Ab^t, M = (I; W'),
%     u = c + v (c the centre of U, |v_j| <= r_j) and x0 = c_x + xi (|xi_l| <= r_x,l),
%     epsilon_i = sup_t (|phi_i(t) z_c + d_i| + |phi_i(t) M| r_x)
%                 + sum_j r_j sum_t |phi_i(t) Bb_j|   [elementary],
%     z_c = M c_x - (I - Ab)^(-1) Bb c, d = Cb (I - Ab)^(-1) Bb c. The sums run exactly up
%     to a step K; for t >= K a Lyapunov matrix of each diagonal block
%     (Ab' P Ab <= rho^2 P) bounds the rest [elementary]; K grows until the rest is below
%     rtol times the bound (it is always added, so rtol only affects tightness).
%   - 'tran2017' (continuous time; the default there): ddma.tran2017_bound, Tran et al.
%     2017 Thm. 3 and Thm. 1 corrected with the square root its proof gives; 'constant'
%     picks the L1 constant ('lam1992', 4j - 3, default; 'tran2017', Tran's 2j - 1).
%   b: struct with type 'peak_error_bound', epsilon, initial_part, input_part (epsilon =
%   initial_part + input_part), method, X0, U, steps, tail, sources, results, note,
%   assumptions, truncation (order and W of bt). Python ddma.reduction.peak_error_bound; docs/methods/tran2017order.md.
d = struct('X0', [], 'U', [], 'method', 'auto', 'rtol', 1e-9, 'max_steps', 1e6, ...
    'constant', 'lam1992');
o = ddma.internal.name_values(d, varargin);
method = o.method;
if strcmp(method, 'auto')
    if bt.continuous, method = 'tran2017'; else, method = 'exact_sum'; end
end
if strcmp(method, 'tran2017'), b = ddma.tran2017_bound(bt, o.X0, o.U, o.constant); return, end
if ~strcmp(method, 'exact_sum')
    error('ddma:peak_error_bound', 'method must be ''auto'', ''exact_sum'' or ''tran2017''');
end
if bt.continuous
    error('ddma:peak_error_bound', ['exact_sum is for discrete time; for a continuous-time ' ...
        'system use ''tran2017'' or discretise it first']);
end
[X0, U] = ddma.internal.bt_boxes(bt, o.X0, o.U);
c = bt.concrete; r = bt.reduced;
A = c.A; Ar = r.A;
n = size(A, 1); k = size(Ar, 1);
Bb = [c.B; r.B];
cx = (X0.lo + X0.hi)' / 2; rx = (X0.hi - X0.lo)' / 2;
cu = (U.lo + U.hi)' / 2; ru = (U.hi - U.lo)' / 2;
zin = [(eye(n) - A) \ (c.B * cu); (eye(k) - Ar) \ (r.B * cu)];
dd = [c.C, -r.C] * zin;                     % error of the steady states
zc = [cx; bt.W' * cx] - zin;
[L1, rho1] = decay(A); [L2, rho2] = decay(Ar);
rho = max(rho1, rho2);
pnorm = @(Z) hypot(sqrt(sum((L1' * Z(1:n, :)) .^ 2, 1)), sqrt(sum((L2' * Z(n + 1:end, :)) .^ 2, 1)));
idx = find(rx > 0);
In = eye(n); Wt = bt.W';
Mcols = [In(:, idx); Wt(:, idx)];
R_init = pnorm(zc);
if ~isempty(idx), R_init = R_init + sum(rx(idx)' .* pnorm(Mcols)); end
nB = pnorm(Bb);                              % ||Bb_j||_P, row
phi1 = c.C; phi2 = -r.C;
p = size(phi1, 1);
sup_init = zeros(p, 1);
S = zeros(p, size(Bb, 2));
steps = 0;
while true
    phiM = phi1 + phi2 * Wt;
    val = abs(phi1 * zc(1:n) + phi2 * zc(n + 1:end) + dd) + abs(phiM) * rx;
    sup_init = max(sup_init, val);
    S = S + abs(phi1 * c.B + phi2 * r.B);
    phi1 = phi1 * A; phi2 = phi2 * Ar;
    steps = steps + 1;
    q = hypot(sqrt(sum((L1 \ phi1') .^ 2, 1)), sqrt(sum((L2 \ phi2') .^ 2, 1)))';  % ||phi_i||_*
    tail_init = abs(dd) + q * R_init;
    tail_sum = (q * nB) / (1 - rho);
    init_part = max(sup_init, tail_init);
    input_part = (S + tail_sum) * ru;
    epsv = init_part + input_part;
    slack = (init_part - sup_init) + tail_sum * ru;
    if all(slack <= o.rtol * max(epsv, realmin)) || steps >= o.max_steps, break, end
end
b = struct('type', 'peak_error_bound', 'epsilon', epsv', 'initial_part', init_part', ...
    'input_part', input_part', 'method', 'exact_sum', 'X0', X0, 'U', U, 'steps', steps, ...
    'tail', slack', 'sources', {{}}, 'results', {{}}, 'note', ['ddma''s exact-sum peak ' ...
    'bound (exact impulse-response sums up to step K, Lyapunov tail; elementary, see ' ...
    'docs/methods/tran2017order.md)'], 'assumptions', {{}});
b.truncation = struct('order', bt.order, 'W', bt.W);
end

function [L, rho] = decay(A)
% Lower Cholesky factor L of P (A' P A - P = -I) and the decay rate rho < 1 with
% ||A x||_P <= rho ||x||_P: the square root of the largest generalised eigenvalue of
% (A' P A, P). Python ddma.reduction._decay.
P = ddma.internal.lyap_solve(A', eye(size(A, 1)), false);
P = (P + P') / 2;
L = chol(P, 'lower');
Mx = L \ (A' * P * A) / L';
rho = sqrt(max(max(eig((Mx + Mx') / 2)), 0));
if ~(rho < 1)
    error('ddma:peak_error_bound', 'no decay rate found (system not stable numerically)');
end
end
