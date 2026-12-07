function P = subcell_points(lo, hi, k, random)
%SUBCELL_POINTS One point in each of the k^n sub-cells of the box [lo, hi] (Ajeleye 2023).
%   P = ddma.subcell_points(lo, hi, k) gives the k^n sub-cell centres (k^n x n), in the
%   order of the Python ddma.growth_bound.subcell_points (last coordinate fastest).
%   ddma.subcell_points(lo, hi, k, true) draws each point uniformly in its sub-cell (with
%   rand, so the points differ from Python's). Every point of the box lies within the
%   sub-cell width (infinity norm) of the point of its own sub-cell, within half of it for
%   centres. Ajeleye, Lavaei and Zamani, L-CSS 2023, Thm. 2 and Fig. 1.
if nargin < 4 || isempty(random), random = false; end
lo = lo(:)'; hi = hi(:)'; n = numel(lo);
if ~(isscalar(k) && k >= 1 && k == round(k))
    error('ddma:subcell_points', 'k must be a positive integer');
end
w = (hi - lo) / k;
N = k ^ n;
idx = zeros(N, n);
r = (0:N-1)';
for j = n:-1:1               % C order: the last coordinate runs fastest
    idx(:, j) = mod(r, k);
    r = floor(r / k);
end
if random, off = rand(N, n); else, off = 0.5; end
P = lo + (idx + off) .* w;
end
