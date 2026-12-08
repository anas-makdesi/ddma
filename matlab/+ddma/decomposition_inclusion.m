function F = decomposition_inclusion(d, n_x, n_u, n_w, varargin)
%DECOMPOSITION_INCLUSION Inclusion function from a decomposition function (Coogan-Arcak 2015).
%   F = ddma.decomposition_inclusion(d, n_x, n_u, n_w, 'origin', '', 'certified', true):
%   [d(x_lo, w_lo, x_hi, w_hi, u), d(x_hi, w_hi, x_lo, w_lo, u)] for a single input point
%   (u_lo == u_hi), d a decomposition function handle d(x, w, xh, wh, u) on rows (Coogan and
%   Arcak, HSCC 2015, Defs. 2-3, Thm. 1, eq. (27); e.g. ddma.sign_stable_decomposition).
%   Disturbance boxes come from the call (the embedding's W). Monotone and thin; the
%   discrete-time embedding step is Thm. 1's box, and the continuous-time embedding is the
%   decomposition approach (Harapanahalli, Jafarpour and Coogan, ADHS 2024, Rem. 10).
%   Python ddma.embedding.decomposition_inclusion (n_w, origin and certified there come
%   from the DecompositionFunction).
if nargin < 3 || isempty(n_u), n_u = 0; end
if nargin < 4 || isempty(n_w), n_w = 0; end
o = ddma.internal.name_values(struct('origin', '', 'certified', true), varargin);
F = ddma.inclusion_function(@(zl, zh) decomp(d, n_x, n_u, zl, zh), n_x, n_u, n_w, ...
    'name', 'decomposition', 'origin', o.origin, 'certified', o.certified, 'source', ...
    ddma.citation('coogan2015efficient', 'Thm. 1, eq. (27)'));
end

function [a, b] = decomp(d, n_x, n_u, z_lo, z_hi)
x_lo = z_lo(:, 1:n_x); x_hi = z_hi(:, 1:n_x);
u_lo = z_lo(:, n_x + 1:n_x + n_u); u_hi = z_hi(:, n_x + 1:n_x + n_u);
w_lo = z_lo(:, n_x + n_u + 1:end); w_hi = z_hi(:, n_x + n_u + 1:end);
if any(u_lo(:) ~= u_hi(:))
    error('ddma:decomposition_inclusion', ...
          'a decomposition function takes one input point (u_lo == u_hi)');
end
if n_u == 0, u_lo = zeros(size(z_lo, 1), 1); end   % as ddma.mixed_monotone_box
a = d(x_lo, w_lo, x_hi, w_hi, u_lo);
b = d(x_hi, w_hi, x_lo, w_lo, u_lo);
if any(a(:) > b(:) + 1e-9 * (1 + abs(b(:))))
    error('ddma:decomposition_inclusion', ...
          'd is not a decomposition function on this box (C2/C3 fail)');
end
end
