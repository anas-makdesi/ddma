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
%   values as the data). Points shared by neighbouring boxes are evaluated once. Widened
%   by a relative 1e-12 against rounding ('margin', 0 to leave this to the caller). Same as
%   the Python ddma.jacobian_image.JacobianBoundImage.box_image with final "vertices" (the "lp" final
%   step is Python only).
o = ddma.internal.name_values(struct('B_lo', [], 'B_hi', [], 'u_hi', [], 'w_lo', 0, ...
    'w_hi', 0, 'points_per_axis', 3, 'margin', 1e-12), varargin);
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
T = r^nf;
P = zeros(T * k, d);  % all evaluation points, box by box within each point index
for c = 0:(T - 1)
    P(c*k + (1:k), :) = zlo + bsxfun(@times, point_frac(c, free, nf, r, t1, d), width);
end
% neighbouring boxes share points (vertices, and face points for r >= 3): evaluate f once
% per distinct point, then spread the values to every box that uses it (the evaluation-side
% form of the thesis' grid algorithm, Sec. 2.2.1, Props. 5-6; Sec. 3.1.2, Props. 11-12)
% (points compared bit for bit, as in Python: -0 and +0 stay apart)
if ufix
    U = repmat(u, T, 1);
    [~, first, back] = unique(bits([P U]), 'rows');
    F = f(P(first, :), U(first, :));
else
    [~, first, back] = unique(bits(P), 'rows');
    F = f(P(first, 1:n), P(first, n+1:end));
end
if ~isequal(size(F), [numel(first) n])
    error('ddma:jacobian_box', 'f must return one row of n values per input row');
end
F = F(back, :);
up = inf(k, n); dn = -inf(k, n);
for c = 0:(T - 1)
    p = P(c*k + (1:k), :);
    fp = F(c*k + (1:k), :);
    above = zhi - p; below = p - zlo;
    rise = zeros(k, n); fall = rise;
    for i = 1:n
        rise(:, i) = sum(max(bsxfun(@times, above, pos(i, :)), bsxfun(@times, below, neg(i, :))), 2);
        fall(:, i) = sum(max(bsxfun(@times, above, neg(i, :)), bsxfun(@times, below, pos(i, :))), 2);
    end
    up = min(up, fp + rise); dn = max(dn, fp - fall);
end
% the box holds the values found; a lower bound above the upper one by more than rounding
% means wrong derivative bounds: such a row is left as it is (and refused by the builders)
fmax = -inf(k, n); fmin = inf(k, n);
for c = 0:(T - 1)
    fp = F(c*k + (1:k), :);
    fmax = max(fmax, fp); fmin = min(fmin, fp);
end
okb = dn - up <= 1e-12 * (1 + max(abs(fmin), abs(fmax)) + abs(dn) + abs(up));
up(okb) = max(up(okb), fmax(okb)); dn(okb) = min(dn(okb), fmin(okb));
wl = o.w_lo(:)'; wh = o.w_hi(:)';
ylo = bsxfun(@plus, dn, wl); yhi = bsxfun(@plus, up, wh);
if o.margin > 0
    ylo = ylo - o.margin * (1 + abs(ylo));
    yhi = yhi + o.margin * (1 + abs(yhi));
end
end

function frac = point_frac(c, free, nf, r, t1, d)
% position of point c in the box, as fractions of the widths (last free axis fastest)
frac = zeros(1, d);
idx = c;
for j = 1:nf
    frac(free(nf - j + 1)) = t1(mod(idx, r) + 1);
    idx = floor(idx / r);
end
end

function B = bits(A)
% the doubles of A as int64 bit patterns (same size)
B = reshape(typecast(A(:), 'int64'), size(A));
end
