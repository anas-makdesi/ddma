function [lo, hi] = msm_box_bounds(Z, Y, d_lo, d_hi, zlo, zhi, signs)
%MSM_BOX_BOUNDS Interval hull of the minimal simulating map over closed boxes (M1.2).
%   [lo, hi] = ddma.msm_box_bounds(Z, Y, d_lo, d_hi, zlo, zhi) with data Z (K x n),
%   Y (K x m), disturbance bounds d_lo, d_hi, and boxes [zlo(a, :), zhi(a, :)] (M x n).
%   Optional signs (m x n, entries -1/0/+1). The lower and upper bounds of S_m grow with z
%   in the order of each output (TAC 2024, eq. (4)), so the hull is
%   [S_lo(lower corner), S_hi(upper corner)] (proof of TAC 2024, Prop. 2; the hull when
%   the data are consistent, an enclosure otherwise); on a cell of a partition it is sigma(q) of
%   TAC 2024, Sec. II-C, eq. (11), i.e. what ddma.fit gives. Python
%   MinimalSimulatingMap.box_bounds.
[~, n] = size(Z); m = size(Y, 2);
if nargin < 7 || isempty(signs), signs = ones(m, n); end
if ~isequal(size(zlo), size(zhi)) || size(zlo, 2) ~= n
    error('ddma:msm_box_bounds', 'boxes must be two M x %d arrays', n);
end
if any(zlo(:) > zhi(:))
    error('ddma:msm_box_bounds', 'boxes must satisfy zlo <= zhi');
end
lo = zeros(size(zlo, 1), m); hi = lo;
for i = 1:m
    neg = signs(i, :) < 0;
    cl = zlo; cl(:, neg) = zhi(:, neg);   % least point in the order of output i
    ch = zhi; ch(:, neg) = zlo(:, neg);   % greatest point
    [l, ~] = ddma.msm_bounds(Z, Y, d_lo, d_hi, cl, signs);
    [~, h] = ddma.msm_bounds(Z, Y, d_lo, d_hi, ch, signs);
    lo(:, i) = l(:, i); hi(:, i) = h(:, i);
end
end
