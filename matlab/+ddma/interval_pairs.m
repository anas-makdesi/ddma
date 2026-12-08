function S = interval_pairs(n, within)
%INTERVAL_PAIRS The boxes [lo, hi] written as points [lo, hi] of R^(2n) with lo <= hi.
%   S = ddma.interval_pairs(n) or ddma.interval_pairs(n, within): the set
%   T^2n = {(lo, hi) : lo <= hi} (Harapanahalli, Jafarpour and Coogan, ADHS 2024, Notation:
%   the state space of an embedding system), optionally with both halves in the box within
%   (a ddma.box of dimension n, or []). Fields: type 'interval_pairs', n, dim = 2n, within;
%   handles contains(z) (one logical per row of z: lo <= hi and the box inside within) and
%   split(z) ([lo, hi] halves of the rows). Python ddma.core.IntervalPairs.
if nargin < 2, within = []; end
n = double(n);
if n < 0 || n ~= round(n), error('ddma:interval_pairs', 'n must be an integer >= 0'); end
if ~isempty(within) && (~isstruct(within) || ~isfield(within, 'dim') || within.dim ~= n)
    error('ddma:interval_pairs', '''within'' must be a box of dimension n');
end
S = struct('type', 'interval_pairs', 'n', n, 'dim', 2 * n, 'within', within);
S.contains = @(z) pairs_contain(n, within, z);
S.split = @(z) split_pairs(n, z);
end

function tf = pairs_contain(n, within, z)
if size(z, 2) ~= 2 * n
    error('ddma:interval_pairs', 'points must have %d coordinates, got %d', 2 * n, size(z, 2));
end
lo = z(:, 1:n); hi = z(:, n + 1:end);
tf = all(lo <= hi, 2);
if ~isempty(within)
    tf = tf & all(bsxfun(@ge, lo, within.lo), 2) & all(bsxfun(@le, hi, within.hi), 2);
end
end

function [lo, hi] = split_pairs(n, z)
lo = z(:, 1:n); hi = z(:, n + 1:end);
end
