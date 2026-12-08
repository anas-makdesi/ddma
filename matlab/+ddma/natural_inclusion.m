function F = natural_inclusion(f, n_x, n_u, n_w, varargin)
%NATURAL_INCLUSION Natural inclusion function of f(x, u, w) (ADHS 2024, Prop. 4).
%   F = ddma.natural_inclusion(f, n_x, n_u, n_w, 'origin', ''): f evaluated in interval
%   arithmetic (Harapanahalli, Jafarpour and Coogan, ADHS 2024, Prop. 4). f takes rows x
%   (k x n_x), u (k x n_u), w (k x n_w) and returns k x n_x, written with the operations
%   ddma.Interval supports (x(:, 1), [a, b] concatenation, sin, .^, ...); it is called once
%   per batch with ddma.Interval arguments. An unsupported operation raises an error.
%   Returns a ddma.inclusion_function. Python ddma.embedding.natural_inclusion.
if nargin < 3 || isempty(n_u), n_u = 0; end
if nargin < 4 || isempty(n_w), n_w = 0; end
o = ddma.internal.name_values(struct('origin', ''), varargin);
F = ddma.inclusion_function(@(zl, zh) natural(f, n_x, n_u, zl, zh), n_x, n_u, n_w, ...
    'name', 'natural', 'origin', o.origin, 'source', ...
    ddma.citation('harapanahalli2024immrax', 'Prop. 4 (natural inclusion function)'));
end

function [lo, hi] = natural(f, n_x, n_u, z_lo, z_hi)
[x, u, w] = ddma.internal.emb_parts(z_lo, z_hi, n_x, n_u);
y = ddma.Interval(f(x, u, w));
lo = y.lo; hi = y.hi;
if size(lo, 1) == 1 && size(z_lo, 1) > 1   % f did not depend on its arguments
    lo = repmat(lo, size(z_lo, 1), 1); hi = repmat(hi, size(z_lo, 1), 1);
end
end
