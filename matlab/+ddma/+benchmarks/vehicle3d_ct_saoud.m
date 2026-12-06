function b = vehicle3d_ct_saoud()
%VEHICLE3D_CT_SAOUD A4: continuous-time vehicle following, 3D (Saoud et al., Sec. VI, eq. (31)).
%   Same entry as Python's ddma.benchmarks.get('vehicle3d_ct_saoud'), read with beta(u, v1)
%   and gamma(d, v2); see the notes for the erratum.
P = ddma.benchmarks.vehicle_saoud_params();
B = @ddma.benchmarks.box;
f = @(X, U, W) [X(:, 3) - X(:, 2), P.beta(U(:, 1), X(:, 2)) / P.M, P.gamma(W(:, 1), X(:, 3)) / P.M];
b.id = 'vehicle3d_ct_saoud';
b.catalogue_id = 'A4';
b.title = 'Continuous-time vehicle following, leader force as disturbance';
b.system = ddma.continuous_time_system(f, B([0 0 0], [P.h_max P.v_max P.v_max]), ...
    B(P.u_min, P.u_max), 'disturbance', B(P.u_min, P.u_max), 'state_names', {'h', 'v1', 'v2'}, ...
    'input_names', {'u'}, 'disturbance_names', {'d'});
b.sets = struct('X', B([0 0 0], [P.h_max P.v_max P.v_max]), 'U', B(P.u_min, P.u_max));
b.noise = ddma.benchmarks.noise_view(b.system);
b.spec = struct('kind', 'safety', 'sets', struct('safe', B([0 0 0], [inf P.v_max P.v_max])), ...
    'formula', '', 'description', 'h > 0 and v1 in [0, v_max], with v2 in [0, v_max] (as for eq. (30))');
b.tags = {'bounded_noise', 'continuous_time', 'monotone', 'nonlinear'};
b.source = P.source;
b.setup = struct('grid', '20 x 14 x 14 states, 10 inputs', 'parameters', P.parameters);
b.setup.tau = P.tau;
b.reported = struct();
b.status = 'partial';
b.notes = [{['Erratum (to confirm): eq. (31) prints m v1'' = beta(u, v2) and m v2'' = gamma(d, v1). ' ...
    'The text calls v1 the follower and v2 the leader velocity, and gamma is defined ' ...
    'on v2; the entry uses beta(u, v1) and gamma(d, v2).'], ...
    ['The source does not print the 3D order or the h range; the entry reuses those ' ...
    'of the 2D case.'], ...
    ['The source calls d the leader''s acceleration, with d in [U_min, U_max] and ' ...
    'm v2'' = gamma(d, v2); the entry calls it the leader force, as its units are.']}, P.notes];
end
