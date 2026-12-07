function b = vehicle_reach_ajeleye()
%VEHICLE_REACH_AJELEYE C2: vehicle reach-avoid with a bounded disturbance
%   ([ajeleye2023datadriven], Sec. IV, eq. (17)). Same entry as Python's
%   ddma.benchmarks.get('vehicle_reach_ajeleye'); see ddma.benchmarks.vehicle_maze.
P = ddma.benchmarks.vehicle_maze_common();
B = @ddma.benchmarks.box;
x3 = pi + 0.3798;
X = B([0 0 -x3], [10 10 x3]);
X0 = ddma.finite_set([0 0.2 0]);
lam = [0.15 0.15 0.015];
b.id = 'vehicle_reach_ajeleye';
b.catalogue_id = 'C2';
b.title = ['Vehicle reaching a target through a maze, bounded disturbance (data-driven ' ...
    'growth bounds)'];
b.system = ddma.continuous_time_system(P.f, X, P.U, 'disturbance', B(-lam, lam), ...
    'initial', X0, P.names{:});
b.sets = struct('X', X, 'U', P.U, 'X0', X0);
b.noise = ddma.benchmarks.noise_view(b.system);
b.spec = struct('kind', 'reach_avoid', 'sets', struct('target', P.target_scots, ...
    'avoid', P.avoid), 'formula', '', 'description', ...
    'reach [9, 9.51] x [0, 0.51] (any orientation) avoiding the obstacles drawn in Fig. 2');
b.tags = {'bounded_noise', 'continuous_time', 'nonlinear', 'path_planning'};
b.source = struct('key', 'ajeleye2023datadriven', 'location', ...
    'Section IV, eq. (17), Table I, Fig. 2', 'notes', ['model from [reissig2017feedback]; ' ...
    'obstacles and target from [rungger2015scotsvehicle]']);
b.setup = struct('tau', 0.25, 'eta_u', [0.3 0.3], 'eta_x_initial', [0.9 0.9 0.001], ...
    'eta_x_optimised', [0.0669 0.0669 0.1899], ...
    'lipschitz_estimated', struct('L_x', 1.1697, 'L_lambda', 1.21), ...
    'X0_source', 'Fig. 2 caption, x0 = [0; 0.2; 0]');
b.reported = struct('controller_domain_states', 927916, 'reduction_vs_naive_grid_percent', ...
    struct('transitions', 54.3, 'time', 59.2, 'memory', 53.8));
b.status = 'partial';
b.notes = {P.obstacle_note};
end
