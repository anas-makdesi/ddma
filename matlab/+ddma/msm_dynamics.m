function S = msm_dynamics(Z, Y, d_lo, d_hi, signs, g_bounds, features)
%MSM_DYNAMICS Box dynamics from the minimal simulating map (roadmap M1.2).
%   S = ddma.msm_dynamics(Z, Y, d_lo, d_hi, signs, g_bounds, features): data (Z, Y) of
%   f + W on the (x, u) coordinates listed in features (default all), signs (m x n, default
%   all +1), g_bounds [] (g = 0) or handle [glo, ghi] = g_bounds(xlo, xhi, ulo, uhi).
%   S.successor_box(xlo, xhi, ulo, uhi) is the hull of S_m over the boxes
%   (ddma.msm_box_bounds) plus g_bounds (thesis Eq. 4.9). ddma.abstraction(Xe, Ue, S)
%   gives the same abstraction as ddma.abstraction(Xe, Ue, ddma.fit(Z, Y, edges, ...),
%   g_bounds, features) on the same partition. Python: SymbolicAbstraction with a
%   MinimalSimulatingMap. successor_box holds the data and bounds given here: changing the
%   fields R, w_lo, w_hi (or the deprecated Y, d_lo, d_hi) afterwards has no effect; call
%   ddma.msm_dynamics again.
[~, n] = size(Z); m = size(Y, 2);
if nargin < 5 || isempty(signs), signs = ones(m, n); end
if nargin < 6, g_bounds = []; end
if nargin < 7, features = []; end
d_lo = d_lo(:)' .* ones(1, m); d_hi = d_hi(:)' .* ones(1, m);
if any(d_lo > d_hi), error('ddma:msm_dynamics', 'need d_lo <= d_hi'); end
S = struct('model', 'msm', 'msm_dynamics', true, 'Z', Z, 'R', Y, 'w_lo', d_lo, 'w_hi', d_hi, ...
    'signs', signs, 'g_bounds', {g_bounds}, 'features', features, ...
    'Y', Y, 'd_lo', d_lo, 'd_hi', d_hi);   % Y, d_lo, d_hi: deprecated names (M1.6)
S.successor_box = @(xlo, xhi, ulo, uhi) box(Z, Y, d_lo, d_hi, signs, g_bounds, features, ...
    xlo, xhi, ulo, uhi);
end

function [lo, hi] = box(Z, Y, d_lo, d_hi, signs, g_bounds, features, xlo, xhi, ulo, uhi)
zlo = [xlo, ulo]; zhi = [xhi, uhi];
if ~isempty(features), zlo = zlo(:, features); zhi = zhi(:, features); end
[lo, hi] = ddma.msm_box_bounds(Z, Y, d_lo, d_hi, zlo, zhi, signs);
if ~isempty(g_bounds)
    [glo, ghi] = g_bounds(xlo, xhi, ulo, uhi);
    lo = lo + glo; hi = hi + ghi;
end
end
