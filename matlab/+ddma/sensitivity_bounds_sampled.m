function S = sensitivity_bounds_sampled(flow, lo, hi, u, W, varargin)
%SENSITIVITY_BOUNDS_SAMPLED Sensitivity bounds from samples (not a bound).
%   S = ddma.sensitivity_bounds_sampled(flow, lo, hi, u, W, 'n_w', [], 'n_samples', 100,
%   'step', 1e-6): the componentwise min and max of dPhi/d(x0, w) (central finite
%   differences with relative step) at n_samples uniform random points of [lo, hi] x W
%   (rand, MATLAB's own generator) plus its corners (up to 12 dimensions), for one input
%   point u ([] for none) (Meyer et al. book 2021 Sec. 5.3, eq. (5.6)). NOT an
%   over-approximation of the set of sensitivities (the book says so), so the result is
%   marked uncertified; the book's optional falsification step is not implemented.
%   flow: ddma.ode_flow struct or handle flow(x, u, w). Same as the Python
%   ddma.interval_reachability.sensitivity_bounds_sampled (other random points).
if nargin < 4, u = []; end
if nargin < 5, W = []; end
o = ddma.internal.name_values(struct('n_w', [], 'n_samples', 100, 'step', 1e-6), varargin);
map = ddma.internal.ir_flow(flow);
lo = double(lo(:)'); hi = double(hi(:)'); n = numel(lo);
n_w = o.n_w;
if isempty(n_w)
    if isempty(W), n_w = 0;
    elseif isstruct(W), n_w = numel(W.lo);
    else, n_w = numel(W{1}); end
end
[wlo, whi] = ddma.internal.ir_util('box', W, n_w);
zlo = [lo, wlo]; zhi = [hi, whi]; m = n + n_w;
pts = bsxfun(@plus, zlo, bsxfun(@times, zhi - zlo, rand(o.n_samples, m)));
if m <= 12
    c = dec2bin(0:2^m - 1, m) == '1';   % rows: corners, last coordinate fastest
    C = repmat(zlo, 2^m, 1); H = repmat(zhi, 2^m, 1);
    C(c) = H(c);
    pts = [C; pts];
end
p = size(pts, 1);
h = o.step * (1 + abs(pts));
plus = zeros(p * m, m); minus = plus;
for j = 1:m
    rows = (0:p - 1) * m + j;
    plus(rows, :) = pts; minus(rows, :) = pts;
    plus(rows, j) = pts(:, j) + h(:, j); minus(rows, j) = pts(:, j) - h(:, j);
end
Z = [plus; minus];
if isempty(u), uu = zeros(size(Z, 1), 0); else, uu = repmat(u(:)', size(Z, 1), 1); end
Y = map(Z(:, 1:n), uu, Z(:, n + 1:end));
Yp = Y(1:p * m, :); Ym = Y(p * m + 1:end, :);
D = (Yp - Ym) ./ (2 * reshape(h', [], 1));   % row (pt, j), column i: dPhi_i/dz_j
s_lo = inf(n, m); s_hi = -inf(n, m);
for j = 1:m
    Dj = D(j:m:end, :);                       % p x n
    s_lo(:, j) = min(Dj, [], 1)'; s_hi(:, j) = max(Dj, [], 1)';
end
origin = sprintf('sampled sensitivities at %d points (book Sec. 5.3; not a bound)', p);
if n_w
    S = ddma.jacobian_bounds(s_lo(:, 1:n), s_hi(:, 1:n), s_lo(:, n + 1:end), ...
        s_hi(:, n + 1:end), 'origin', origin, 'certified', false);
else
    S = ddma.jacobian_bounds(s_lo, s_hi, [], [], 'origin', origin, 'certified', false);
end
end
