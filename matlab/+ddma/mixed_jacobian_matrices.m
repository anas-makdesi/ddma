function [M_lo, M_hi] = mixed_jacobian_matrices(jacobian, z_lo, z_hi, n_x, n_u, varargin)
%MIXED_JACOBIAN_MATRICES The mixed Jacobian matrix of ADHS 2024, Prop. 7.
%   [M_lo, M_hi] = ddma.mixed_jacobian_matrices(jacobian, z_lo, z_hi, n_x, n_u, 'center',
%   [], 'permutation', []): k x n_out x n_z; column sigma(i) is that column of the interval
%   Jacobian over the box whose coordinates sigma(1), ..., sigma(i) span their intervals and
%   the others sit at the centre (Harapanahalli, Jafarpour and Coogan, ADHS 2024, Def. 6,
%   Prop. 7). permutation: sigma as 1-based indices (default the identity order; Python
%   uses 0-based indices). jacobian as in ddma.jacobian_inclusion. Prop. 7(i): for every xi
%   in the box, f(xi) in [M](xi - c) + f(c). Python ddma.embedding.mixed_jacobian_matrices.
if nargin < 5 || isempty(n_u), n_u = 0; end
o = ddma.internal.name_values(struct('center', [], 'permutation', []), varargin);
jacobian = ddma.internal.emb_check_jacobian(jacobian);
c = ddma.internal.emb_center(z_lo, z_hi, o.center);
sigma = ddma.internal.emb_permutation(o.permutation, size(z_lo, 2));
[M_lo, M_hi] = ddma.internal.emb_mixed(jacobian, z_lo, z_hi, c, n_x, n_u, sigma, false);
end
