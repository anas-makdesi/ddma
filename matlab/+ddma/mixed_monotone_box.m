function [ylo, yhi] = mixed_monotone_box(d, xlo, xhi, W, u)
%MIXED_MONOTONE_BOX Two-point box image of a mixed-monotone system (Coogan and Arcak 2015).
%   [ylo, yhi] = ddma.mixed_monotone_box(d, xlo, xhi, W, u): boxes that contain
%   F([xlo, xhi], u, W) by Thm. 1, eq. (27): [d(xlo, wlo, xhi, whi, u), d(xhi, whi, xlo, wlo,
%   u)] for each disturbance box [wlo, whi] of W, widened by a relative 1e-12 against
%   rounding. d: a decomposition function handle d(x, w, xh, wh, u) (rows; e.g. from
%   ddma.sign_stable_decomposition); xlo, xhi: k x n; W: cell array of {wlo, whi} pairs (rows
%   of length nw), or [] without disturbance; u: k x m (or one row). ylo, yhi: k x n x L.
%   Same as the Python DecompositionFunction.box_image (there (k, n) for L = 1, (L, k, n)
%   otherwise).
[k, n] = size(xlo);
if nargin < 5 || isempty(u), u = zeros(k, 1); end
if size(u, 1) == 1, u = repmat(u, k, 1); end
if isempty(W), W = {{zeros(1, 0), zeros(1, 0)}}; end
L = numel(W);
ylo = zeros(k, n, L); yhi = ylo;
for l = 1:L
    wlo = repmat(W{l}{1}(:)', k, 1); whi = repmat(W{l}{2}(:)', k, 1);
    a = d(xlo, wlo, xhi, whi, u);
    b = d(xhi, whi, xlo, wlo, u);
    if any(a(:) > b(:) + 1e-9 * (1 + abs(b(:))))
        error('ddma:mixed_monotone_box', ['d(lo, w_lo, hi, w_hi) exceeds d(hi, w_hi, lo, ' ...
              'w_lo): d is not a decomposition function on this box']);
    end
    lo = min(a, b); hi = max(a, b);
    ylo(:, :, l) = lo - 1e-12 * (1 + abs(lo));
    yhi(:, :, l) = hi + 1e-12 * (1 + abs(hi));
end
end
