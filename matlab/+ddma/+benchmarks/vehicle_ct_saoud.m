function b = vehicle_ct_saoud()
%VEHICLE_CT_SAOUD A4: continuous-time vehicle following, 2D (Saoud et al., Sec. VI, eq. (30)).
%   Same entry as Python's ddma.benchmarks.get('vehicle_ct_saoud'); see the docstring of
%   ddma.benchmarks.vehicle_saoud for the equations and the notes for the open points.
P = ddma.benchmarks.vehicle_saoud_params();
B = @ddma.benchmarks.box;
f = @(X, U, W) [W(:, 1) - X(:, 2), P.beta(U(:, 1), X(:, 2)) / P.M];
b.id = 'vehicle_ct_saoud';
b.catalogue_id = 'A4';
b.title = 'Continuous-time vehicle following, leader velocity as disturbance';
b.system = ddma.benchmarks.make_system(f, 'continuous', 2, 1, 1, 'tau', P.tau, ...
    'state_names', {{'h', 'v'}}, 'input_names', {{'u'}}, 'disturbance_names', {{'d'}});
b.sets = struct('X', B([0 0], [P.h_max P.v_max]), 'U', B(P.u_min, P.u_max));
b.noise = ddma.benchmarks.make_noise(B(0, P.v_max));
b.spec = struct('kind', 'safety', 'sets', struct('safe', B([0 0], [inf P.v_max])), ...
    'formula', '', 'description', ['h > 0 and v in [0, v_max] (open at h = 0 in the source). ' ...
    'The source calls it lower closed for the order y <=_2 x iff y1 >= x1, y2 <= x2 because the ' ...
    'model keeps v >= 0; as a box in R^2 it is not lower closed in v']);
b.tags = {'bounded_noise', 'continuous_time', 'monotone', 'nonlinear'};
b.source = P.source;
b.setup = struct('grids', {{'20 x 14 states, 10 inputs', '280 x 60 states, 10 inputs (eta = 0.25)'}}, ...
    'data_driven', '70 x 20 states, 10 inputs, 1e4 samples at the maximal disturbance', ...
    'order', 'y <=_2 x iff y1 >= x1 and y2 <= x2', 'parameters', P.parameters);
b.reported = struct('epsilon_20x14', [7 7], 'safe_cells_model_based_70x20', 1172, ...
    'safe_cells_data_driven_70x20', 1200, 'xi', [0.5 0.5], 'p_s', 2.2878e-5, 'beta', 0.1, ...
    'N_required', 517939, 'monte_carlo_success', [918 1000]);
b.status = 'partial';
b.notes = [P.notes, {['The paper prints N >= 517 939 for (27); with M = 14000, beta = 0.1 and the ' ...
    'exact p_s = 0.25/10927.5, (27) gives N >= 517 932 (517 933 with the rounded p_s). The printed value is copied.']}];
end
