function J = jacobian_bounds(x_lo, x_hi, w_lo, w_hi, varargin)
%JACOBIAN_BOUNDS Elementwise bounds on dF/dx and dF/dw (interval reachability, TIRA).
%   J = ddma.jacobian_bounds(x_lo, x_hi, w_lo, w_hi, 'origin', '', 'certified', true):
%   x_lo, x_hi (n x n), w_lo, w_hi (n x n_w; [] without disturbance). A third dimension k
%   gives one set of bounds per box (local bounds, book Sec. 10.2): n x n x k. Entries may
%   be infinite on one side (book Assumptions 4.1, 4.2, 5.1 need each entry bounded on one
%   side only); in continuous time the diagonal of x is not used and may be +-Inf.
%   origin: where the bounds come from; certified: whether they are known to hold (false
%   for ddma.sensitivity_bounds_sampled). Same as the Python
%   ddma.interval_reachability.JacobianBounds (whose batch axis comes first).
if nargin < 3, w_lo = []; end
if nargin < 4, w_hi = []; end
o = ddma.internal.name_values(struct('origin', '', 'certified', true), varargin);
if ~isequal(size(x_lo), size(x_hi)) || size(x_lo, 1) ~= size(x_lo, 2)
    error('ddma:jacobian_bounds', 'x_lo and x_hi must be square (n x n x k) of the same size');
end
if isempty(w_lo) ~= isempty(w_hi)
    error('ddma:jacobian_bounds', 'give both w_lo and w_hi or neither');
end
if ~isequal(size(w_lo), size(w_hi))
    error('ddma:jacobian_bounds', 'w_lo and w_hi must have the same size');
end
bad = @(lo, hi) any(lo(:) > hi(:)) || any(isnan(lo(:))) || any(isnan(hi(:)));
if bad(x_lo, x_hi) || bad(w_lo, w_hi)
    error('ddma:jacobian_bounds', 'Jacobian bounds need lo <= hi');
end
n = size(x_lo, 1);
if isempty(w_lo), n_w = 0; else, n_w = size(w_lo, 2); end
J = struct('type', 'jacobian_bounds', 'x_lo', double(x_lo), 'x_hi', double(x_hi), ...
    'w_lo', double(w_lo), 'w_hi', double(w_hi), 'n', n, 'n_w', n_w, ...
    'origin', o.origin, 'certified', logical(o.certified));
end
