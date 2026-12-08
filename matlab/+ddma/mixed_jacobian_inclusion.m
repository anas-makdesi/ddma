function F = mixed_jacobian_inclusion(f, jacobian, n_x, n_u, n_w, varargin)
%MIXED_JACOBIAN_INCLUSION Mixed Jacobian-based inclusion function (ADHS 2024, Prop. 7(ii)).
%   F = ddma.mixed_jacobian_inclusion(f, jacobian, n_x, n_u, n_w, 'center', [],
%   'permutation', [], 'origin', '', 'certified', true): f(c) + [M]([xi] - c) with the
%   mixed Jacobian matrix of ddma.mixed_jacobian_matrices (Harapanahalli, Jafarpour and
%   Coogan, ADHS 2024, Prop. 7(ii)). Never looser than ddma.jacobian_inclusion with the same
%   centre when jacobian is a handle whose natural inclusion is monotone; with constant
%   bounds the two coincide. permutation is 1-based. Python
%   ddma.embedding.mixed_jacobian_inclusion.
if nargin < 4 || isempty(n_u), n_u = 0; end
if nargin < 5 || isempty(n_w), n_w = 0; end
o = ddma.internal.name_values(struct('center', [], 'permutation', [], 'origin', '', ...
    'certified', true), varargin);
jacobian = ddma.internal.emb_check_jacobian(jacobian);
F = ddma.inclusion_function(@(zl, zh) mixed(f, jacobian, n_x, n_u, o, zl, zh), ...
    n_x, n_u, n_w, 'name', 'mixed_jacobian', 'origin', o.origin, 'certified', o.certified, ...
    'source', ddma.citation('harapanahalli2024immrax', ...
    'Def. 6, Prop. 7 (mixed Jacobian-based inclusion function)'));
end

function [lo, hi] = mixed(f, jacobian, n_x, n_u, o, z_lo, z_hi)
c = ddma.internal.emb_center(z_lo, z_hi, o.center);
sigma = ddma.internal.emb_permutation(o.permutation, size(z_lo, 2));
[M_lo, M_hi] = ddma.internal.emb_mixed(jacobian, z_lo, z_hi, c, n_x, n_u, sigma, false);
[lo, hi] = ddma.internal.emb_affine(ddma.internal.emb_eval_point(f, c, n_x, n_u), ...
    M_lo, M_hi, z_lo, z_hi, c);
end
