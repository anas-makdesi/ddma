function S = finite_set(points)
%FINITE_SET A finite set of distinct points as a core set record (roadmap M1.3).
%   S = ddma.finite_set(points): points is k x n, one point per row. A row vector is one
%   point; k scalars are a column (Python reads a 1-D array as k scalars). Struct with type 'finite_set', points, dim and the handles
%     contains(x)  one logical per row of x (exact equality of coordinates),
%     index(x)     the 1-based row of each row of x in points (0 where it is none),
%     sample(m)    m points drawn uniformly among the elements (m x n),
%     box_hull()   the smallest ddma.box containing the points.
%   Same as the Python ddma.core.FiniteSet (to_dict: type, points), whose indices are 0-based.
points = double(points);
if isempty(points) || ndims(points) ~= 2
    error('ddma:finite_set', 'points must be a non-empty k x n array');
end
if any(~isfinite(points(:))), error('ddma:finite_set', 'points must be finite'); end
if size(unique(points, 'rows'), 1) ~= size(points, 1)
    error('ddma:finite_set', 'points must be distinct');
end
S = struct('type', 'finite_set', 'points', points, 'dim', size(points, 2));
S.index = @(x) point_index(points, x);
S.contains = @(x) point_index(points, x) > 0;
S.sample = @(m) points(ddma.internal.rand_int(1, size(points, 1), m, 1), :);
S.box_hull = @() ddma.box(min(points, [], 1), max(points, [], 1));
end

function k = point_index(points, x)
if size(x, 2) ~= size(points, 2)
    error('ddma:finite_set', 'points must have %d coordinates, got %d', size(points, 2), size(x, 2));
end
k = zeros(size(x, 1), 1);
for i = 1:size(x, 1)
    hit = find(all(bsxfun(@eq, points, x(i, :)), 2), 1);
    if ~isempty(hit), k(i) = hit; end
end
end
