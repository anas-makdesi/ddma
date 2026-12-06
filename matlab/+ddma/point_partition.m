function P = point_partition(points)
%POINT_PARTITION The partition of a finite set of points into its singletons (roadmap M1.3).
%   P = ddma.point_partition(points) with points k x nu (one point per row), or a
%   ddma.finite_set. Pass P instead of the input edges to ddma.abstraction: input p then
%   stands for the single input points(p, :), models are evaluated on the box [u_p, u_p], and
%   a map from ddma.fit / ddma.bd_fit is read at the cell of its input grid that contains
%   u_p (so the map's edges only have to match the state edges). When the whole successor box
%   (the enclosure of g included) is constant in the input on each input cell, the cell
%   centres give the same abstraction as the cells. Rows are points: scalar modes are a
%   column, [0; 0.25; 0.5] (Python's 1-D array [0, 0.25, 0.5]); a row vector is one point.
%   Struct with type 'finite_point_partition', set (the ddma.finite_set), points, n_cells,
%   ndim and the handles index_of(x) (1-based cell of each row of x; error if a row is not a
%   point), cell(q) (the one-point ddma.finite_set) and cells_meeting(S) (the points in a set
%   with a contains handle). Same as the Python ddma.FinitePointPartition (cells 0-based).
if isstruct(points) && isfield(points, 'type') && strcmp(points.type, 'finite_set')
    S = points;
else
    S = ddma.finite_set(points);
end
pts = S.points;
P = struct('type', 'finite_point_partition', 'set', S, 'points', pts, ...
           'n_cells', size(pts, 1), 'ndim', size(pts, 2));
P.index_of = @(x) index_of(S, x);
P.cell = @(q) ddma.finite_set(pts(q, :));
P.cells_meeting = @(T) find(T.contains(pts));
end

function q = index_of(S, x)
q = S.index(x);
if any(q == 0), error('ddma:point_partition', 'some points are not points of the partition'); end
end
