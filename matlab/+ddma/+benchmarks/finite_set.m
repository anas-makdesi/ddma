function S = finite_set(points)
%FINITE_SET Finite set of points as a struct with field points (one point per row).
%   For discrete inputs such as the modes of a switched system. Mirrors Python's
%   ddma.benchmarks.FiniteSet.
%   Provisional: may change without a deprecation period until roadmap item M1.5.
points = double(points);
if isvector(points) && size(points, 2) ~= 1 && size(points, 1) == 1, points = points(:); end
if isempty(points), error('ddma:benchmarks:finite_set', 'points must be non-empty'); end
S = struct('points', points);
end
