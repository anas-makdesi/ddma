function S = sensitivity_bounds_interval(J, tau, order)
%SENSITIVITY_BOUNDS_INTERVAL Sound sensitivity bounds at tau from Jacobian bounds (interval analysis).
%   S = ddma.sensitivity_bounds_interval(J, tau, order): bounds on dPhi(tau)/dx0 and
%   dPhi(tau)/dw (a ddma.jacobian_bounds) from bounds J on df/dx (finite, diagonal
%   included) and df/dw on an invariant state space, for constant disturbances (Meyer et al.
%   book 2021 Assumption 5.2, Prop. 5.2 with Prop. 2.2): the sensitivity system dS/dt =
%   J(t) S, S(0) = I (eq. (5.5)) is linear with J(t) in the interval matrix, so a
%   truncated Taylor series of the interval matrix exponential plus the remainder C1(tau)
%   encloses S(tau). The disturbance is treated as extra states with dw/dt = 0 (Sec. 5.1).
%   order: the Taylor order r > ||J||_inf tau - 2 (default []: the smallest such r whose
%   remainder is at most 1e-12, a choice of ddma; any valid r keeps the enclosure). Same as
%   the Python ddma.interval_reachability.sensitivity_bounds_interval.
if nargin < 3, order = []; end
if ndims(J.x_lo) > 2
    error('ddma:sensitivity_bounds_interval', 'needs one set of bounds (n x n)');
end
all_ = [J.x_lo(:); J.x_hi(:); J.w_lo(:); J.w_hi(:)];
if any(~isfinite(all_))
    error('ddma:sensitivity_bounds_interval', ...
          'interval analysis of the sensitivity needs finite Jacobian bounds');
end
n = J.n; n_w = J.n_w; m = n + n_w;
A_lo = zeros(m); A_hi = zeros(m);
A_lo(1:n, 1:n) = J.x_lo; A_hi(1:n, 1:n) = J.x_hi;
if n_w, A_lo(1:n, n + 1:end) = J.w_lo; A_hi(1:n, n + 1:end) = J.w_hi; end
tau = double(tau);
nrm = max(sum(max(abs(A_lo), abs(A_hi)), 2));
nt = nrm * tau;
r_min = max(0, floor(nt - 2) + 1);
if isempty(order)
    r = r_min;
    while rem_(r, nt) > 1e-12 && r < r_min + 200, r = r + 1; end
else
    r = round(order);
end
if r < r_min
    error('ddma:sensitivity_bounds_interval', 'the Taylor order must exceed ||A|| tau - 2 = %.3g', nt - 2);
end
Alo = A_lo * tau; Ahi = A_hi * tau;
Tlo = eye(m); Thi = eye(m); Slo = eye(m); Shi = eye(m);
for i = 1:r
    [Tlo, Thi] = imatmul(Tlo, Thi, Alo, Ahi);
    [Tlo, Thi] = imul(Tlo, Thi, 1 / i, 1 / i);
    Slo = Slo + Tlo; Shi = Shi + Thi;
end
e = rem_(r, nt);
lo = Slo - e; hi = Shi + e;
origin = sprintf('interval analysis of the sensitivity system (book Prop. 5.2, Taylor order %d)', r);
if ~isempty(J.origin), origin = [origin ' from Jacobian bounds: ' J.origin]; end
if n_w
    S = ddma.jacobian_bounds(lo(1:n, 1:n), hi(1:n, 1:n), lo(1:n, n + 1:end), ...
        hi(1:n, n + 1:end), 'origin', origin, 'certified', J.certified);
else
    S = ddma.jacobian_bounds(lo(1:n, 1:n), hi(1:n, 1:n), [], [], 'origin', origin, ...
        'certified', J.certified);
end
S.order = r;
end

function e = rem_(r, nt)
% remainder (||A|| tau)^(r+1) / (r+1)! * (r+2) / (r+2 - ||A|| tau), in log space
if nt <= 0, e = 0; return, end
e = exp((r + 1) * log(nt) - gammaln(r + 2)) * (r + 2) / (r + 2 - nt);
end

function [lo, hi] = imul(alo, ahi, blo, bhi)
% interval product, elementwise; 0 * Inf contributes 0 (as Python's _mul)
p = cat(3, alo .* blo, alo .* bhi, ahi .* blo, ahi .* bhi);
p(isnan(p)) = 0;
lo = min(p, [], 3); hi = max(p, [], 3);
end

function [lo, hi] = imatmul(alo, ahi, blo, bhi)
% interval matrix product (sums of interval products)
[p, q] = size(alo); s = size(blo, 2);
lo = zeros(p, s); hi = zeros(p, s);
for k = 1:q
    [l, h] = imul(repmat(alo(:, k), 1, s), repmat(ahi(:, k), 1, s), ...
        repmat(blo(k, :), p, 1), repmat(bhi(k, :), p, 1));
    lo = lo + l; hi = hi + h;
end
end
