function P = vehicle_maze_common()
%VEHICLE_MAZE_COMMON Shared parts of the C2 maze entries (vehicle_patrol_reissig,
%   vehicle_reach_ajeleye, vehicle_reach_kazemi); see the docstring of Python's
%   ddma.benchmarks.vehicle_maze for the sources.
P.obstacles_2d = [1.0 1.2 0.0 9.0; 2.2 2.4 0.0 5.0; 2.2 2.4 6.0 10.0; 3.4 3.6 0.0 9.0; ...
    4.6 4.8 1.0 10.0; 5.8 6.0 0.0 6.0; 5.8 6.0 7.0 10.0; 7.0 7.2 1.0 10.0; ...
    8.2 8.4 0.0 8.5; 8.4 9.3 8.3 8.5; 9.3 10.0 7.1 7.3; 8.4 9.3 5.9 6.1; ...
    9.3 10.0 4.7 4.9; 8.4 9.3 3.5 3.7; 9.3 10.0 2.3 2.5];
members = cell(1, size(P.obstacles_2d, 1));
for k = 1:numel(members)
    o = P.obstacles_2d(k, :);
    members{k} = ddma.box([o(1) o(3) -inf], [o(2) o(4) inf]);
end
P.avoid = ddma.union_set(members);
P.f = @(X, U, W) vector_field(X, U) + W;
P.U = ddma.box([-1 -1], [1 1]);
P.target_scots = ddma.box([9 0 -inf], [9.51 0.51 inf]);
P.names = {'state_names', {'x1', 'x2', 'x3'}, 'input_names', {'u1', 'u2'}, ...
    'disturbance_names', {'w1', 'w2', 'w3'}};
P.obstacle_note = ['The obstacle coordinates are printed in none of the papers; they are ' ...
    'those of the SCOTS vehicle example [rungger2015scotsvehicle] (15 boxes, removed from the ' ...
    'state grid as outer approximations), checked by eye against the figure of each source.'];
end

function F = vector_field(X, U)
alpha = atan(tan(U(:, 2)) / 2);
s = U(:, 1) ./ cos(alpha);
F = [s .* cos(alpha + X(:, 3)), s .* sin(alpha + X(:, 3)), U(:, 1) .* tan(U(:, 2))];
end
