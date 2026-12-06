function S = finite_set(points)
%FINITE_SET Finite set of points: since roadmap M1.5 the core set ddma.finite_set.
%   S = ddma.benchmarks.finite_set(points), one point per row. Unlike ddma.finite_set, a row
%   vector is read as that many scalars (as before M1.5, and as Python's FiniteSet reads a
%   1-D array). Python's ddma.benchmarks.FiniteSet is ddma.core.FiniteSet.
points = double(points);
if isvector(points) && size(points, 2) ~= 1 && size(points, 1) == 1, points = points(:); end
S = ddma.finite_set(points);
end
