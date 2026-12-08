function [ylo, yhi] = jacobian_box(f, A_lo, A_hi, xlo, xhi, u, varargin)
%JACOBIAN_BOX Box image of a known map with bounded Jacobian (thesis Ch. 3, Sec. 3.1.2).
%   [ylo, yhi] = ddma.jacobian_box(f, A_lo, A_hi, xlo, xhi, u, 'B_lo', [], 'B_hi', [],
%   'u_hi', [], 'w_lo', 0, 'w_hi', 0, 'points_per_axis', 3): boxes (k x n) that contain
%   f(x, u') + w for every x in [xlo, xhi] (k x n), w in [w_lo, w_hi] and u' = u (k x m, or
%   one row), or u' in [u, u_hi] when 'u_hi' is given (then 'B_lo', 'B_hi' are needed). f:
%   handle f(x, u) on rows (k x n result); A_lo, A_hi (n x n): bounds of df/dx (any sign);
%   B_lo, B_hi (n x m): bounds of df/du. f is evaluated at points_per_axis points per
%   non-degenerate axis of each box, ends included (2: the vertices; 3: also the edge
%   midpoints and the centre); the growth cone of each point is bounded at the box's
%   vertices and the best point kept (thesis eqs. (3.10)-(3.11), Prop. 10 with these exact
%   values as the data). Widened by a relative 1e-12 against rounding. Same as the Python
%   ddma.jacobian_image.JacobianBoundImage.box_image with final "vertices" (the "lp" final
%   step is Python only).
o = ddma.internal.name_values(struct('B_lo', [], 'B_hi', [], 'u_hi', [], 'w_lo', 0, ...
    'w_hi', 0, 'points_per_axis', 3), varargin);
[k, n] = size(xlo);
if ~isequal(size(xhi), [k n]) || any(xlo(:) > xhi(:))
    error('ddma:jacobian_box', 'xlo and xhi must have the same size with xlo <= xhi');
end
if ~isequal(size(A_lo), [n n]) || ~isequal(size(A_hi), [n n]) || any(A_lo(:) > A_hi(:))
    error('ddma:jacobian_box', 'A_lo, A_hi must be n x n with A_lo <= A_hi');
end
if size(u, 1) == 1, u = repmat(u, k, 1); end
if isempty(o.u_hi)
    zlo = xlo; zhi = xhi; Jlo = A_lo; Jhi = A_hi; ufix = true;
else
    if isempty(o.B_lo) || isempty(o.B_hi)
        error('ddma:jacobian_box', 'input boxes need the input Jacobian bounds B_lo, B_hi');
    end
    uh = o.u_hi; if size(uh, 1) == 1, uh = repmat(uh, k, 1); end
    if any(u(:) > uh(:)), error('ddma:jacobian_box', 'u must be <= u_hi'); end
    zlo = [xlo u]; zhi = [xhi uh]; Jlo = [A_lo o.B_lo]; Jhi = [A_hi o.B_hi]; ufix = false;
end
r = o.points_per_axis;
if r < 1, error('ddma:jacobian_box', 'points_per_axis must be at least 1'); end
d = size(zlo, 2);
width = zhi - zlo;
free = find(any(width > 0, 1));
if r > 1, t1 = linspace(0, 1, r); else, t1 = 0.5; end
nf = numel(free);
pos = max(Jhi, 0); neg = max(-Jlo, 0);
up = inf(k, n); dn = -inf(k, n);
for c = 0:(r^nf - 1)
    frac = zeros(1, d);
    idx = c;
    for j = 1:nf
        frac(free(nf - j + 1)) = t1(mod(idx, r) + 1);
        idx = floor(idx / r);
    end
    p = zlo + bsxfun(@times, frac, width);
    if ufix, fp = f(p, u); else, fp = f(p(:, 1:n), p(:, n+1:end)); end
    if ~isequal(size(fp), [k n])
        error('ddma:jacobian_box', 'f must return a k x n array');
    end
    above = zhi - p; below = p - zlo;
    rise = zeros(k, n); fall = rise;
    for i = 1:n
        rise(:, i) = sum(max(bsxfun(@times, above, pos(i, :)), bsxfun(@times, below, neg(i, :))), 2);
        fall(:, i) = sum(max(bsxfun(@times, above, neg(i, :)), bsxfun(@times, below, pos(i, :))), 2);
    end
    up = min(up, fp + rise); dn = max(dn, fp - fall);
end
wl = o.w_lo(:)'; wh = o.w_hi(:)';
ylo = bsxfun(@plus, dn, wl); yhi = bsxfun(@plus, up, wh);
ylo = ylo - 1e-12 * (1 + abs(ylo));
yhi = yhi + 1e-12 * (1 + abs(yhi));
end
