function F = jacobian_bound_inclusion(f, A_lo, A_hi, n_u, varargin)
%JACOBIAN_BOUND_INCLUSION Inclusion function from the bounded-derivative box image (thesis Ch. 3).
%   F = ddma.jacobian_bound_inclusion(f, A_lo, A_hi, n_u, 'B_lo', [], 'B_hi', [], 'w_lo', 0,
%   'w_hi', 0, 'points_per_axis', 3, 'origin', '', 'certified', true): the box image of
%   ddma.jacobian_box (Anas Makdesi's bounded-derivative image of a known map f(x, u) with
%   df/dx in [A_lo, A_hi]; thesis Sec. 3.1.2, Prop. 7, Prop. 10). Its additive disturbance
%   box [w_lo, w_hi] is part of the image (so n_w = 0, and the record keeps it in
%   additive_disturbance); input boxes need B_lo, B_hi (bounds of df/du). Python
%   ddma.embedding.jacobian_bound_inclusion of a JacobianBoundImage (final 'vertices').
if nargin < 4 || isempty(n_u), n_u = 0; end
o = ddma.internal.name_values(struct('B_lo', [], 'B_hi', [], 'w_lo', 0, 'w_hi', 0, ...
    'points_per_axis', 3, 'origin', '', 'certified', true), varargin);
n_x = size(A_lo, 1);
wl = o.w_lo(:)'; wh = o.w_hi(:)';
if isscalar(wl), wl = repmat(wl, 1, n_x); end
if isscalar(wh), wh = repmat(wh, 1, n_x); end
F = ddma.inclusion_function(@(zl, zh) jb_image(f, A_lo, A_hi, n_x, n_u, o, zl, zh), ...
    n_x, n_u, 0, 'name', 'jacobian_bounds', 'origin', o.origin, ...
    'certified', o.certified, 'additive_disturbance', {wl, wh}, 'source', ...
    ddma.citation('makdesi2023thesis', 'Sec. 3.1.2, Prop. 7, Prop. 10'));
end

function [lo, hi] = jb_image(f, A_lo, A_hi, n_x, n_u, o, z_lo, z_hi)
x_lo = z_lo(:, 1:n_x); x_hi = z_hi(:, 1:n_x);
u_lo = z_lo(:, n_x + 1:end); u_hi = z_hi(:, n_x + 1:end);
args = {'w_lo', o.w_lo, 'w_hi', o.w_hi, 'points_per_axis', ...
    o.points_per_axis, 'margin', 0};  % the embedding widens the box itself
if n_u == 0 || isequal(u_lo, u_hi)
    [lo, hi] = ddma.jacobian_box(f, A_lo, A_hi, x_lo, x_hi, u_lo, args{:});
else
    [lo, hi] = ddma.jacobian_box(f, A_lo, A_hi, x_lo, x_hi, u_lo, args{:}, 'u_hi', u_hi, ...
        'B_lo', o.B_lo, 'B_hi', o.B_hi);
end
end
