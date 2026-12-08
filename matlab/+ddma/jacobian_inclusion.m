function F = jacobian_inclusion(f, jacobian, n_x, n_u, n_w, varargin)
%JACOBIAN_INCLUSION Jacobian-based inclusion function (ADHS 2024, Prop. 5).
%   F = ddma.jacobian_inclusion(f, jacobian, n_x, n_u, n_w, 'center', [], 'origin', '',
%   'certified', true): [f](xi) = f(c) + [J]([xi] - c) (Harapanahalli, Jafarpour and Coogan,
%   ADHS 2024, Prop. 5). jacobian: a handle J(x, u, w) -> k x n_x x n_z of
%   d f / d(x, u, w) written with ddma.Interval operations (its natural inclusion is the
%   interval Jacobian over the box; build it e.g. with reshape([J11, J21, J12, J22], [], 2,
%   2)), or a pair {J_lo, J_hi} (n_x x n_z) of constant bounds valid on every box used
%   (then certified says whether they are known to hold). center: the point c (default the
%   box midpoint); it must lie in the box. Python ddma.embedding.jacobian_inclusion.
if nargin < 4 || isempty(n_u), n_u = 0; end
if nargin < 5 || isempty(n_w), n_w = 0; end
o = ddma.internal.name_values(struct('center', [], 'origin', '', 'certified', true), varargin);
jacobian = ddma.internal.emb_check_jacobian(jacobian);
F = ddma.inclusion_function(@(zl, zh) jac(f, jacobian, n_x, n_u, o.center, zl, zh), ...
    n_x, n_u, n_w, 'name', 'jacobian', 'origin', o.origin, 'certified', o.certified, ...
    'source', ddma.citation('harapanahalli2024immrax', ...
    'Prop. 5 (Jacobian-based inclusion function)'));
end

function [lo, hi] = jac(f, jacobian, n_x, n_u, center, z_lo, z_hi)
c = ddma.internal.emb_center(z_lo, z_hi, center);
[J_lo, J_hi] = ddma.internal.emb_jacobian(jacobian, z_lo, z_hi, n_x, n_u, n_x);
[lo, hi] = ddma.internal.emb_affine(ddma.internal.emb_eval_point(f, c, n_x, n_u), ...
    J_lo, J_hi, z_lo, z_hi, c);
end
