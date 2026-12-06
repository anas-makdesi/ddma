function b = thermal_two_zone()
%THERMAL_TWO_ZONE A10: linear two-zone thermal cell (hierarchical manuscript, eqs. (1), (25)).
%   Same entry as Python's ddma.benchmarks.get('thermal_two_zone'): x+ = A x + B u + E w
%   (E is D in the manuscript), as a ddma.linear_system.
A = [0.85 -0.25; 0.05 0.60]; Bm = diag([0.15 0.10]); E = 0.1 * eye(2);
B = @ddma.benchmarks.box;
C = B([-1 -1], [1 1]);
b.id = 'thermal_two_zone';
b.catalogue_id = 'A10';
b.title = 'Linear two-zone thermal cell (not monotone)';
b.system = ddma.linear_system(A, Bm, C, B([-1 -1], [1 1]), 'E', E, ...
    'disturbance', B([-0.4 -0.4], [0.4 0.4]), 'state_names', {'T1', 'T2'}, ...
    'input_names', {'u1', 'u2'}, 'disturbance_names', {'w1', 'w2'});
b.sets = struct('X', C, 'U', B([-1 -1], [1 1]));
b.noise = ddma.benchmarks.noise_view(b.system);
b.spec = struct('kind', 'safety', 'sets', struct('safe', C), 'formula', '', ...
    'description', 'comfort band C = [-1, 1]^2 (output y = x)');
b.tags = {'bounded_noise', 'linear'};
b.source = struct('key', 'makdesi_hierarchical', ...
    'location', 'Section II, eq. (1); Section VI, eq. (25)', 'notes', '');
b.setup = struct('interface_gain_K', [-3 0; 0 -2], 'Q_lyap', '10 I', 'C_output', 'I', ...
    'controller', 'hierarchical, monotone embedding, learned monotone barrier (2 x 60)');
b.reported = struct('alpha', 0.332, 'gamma_bar_w', 0.662, 'delta', [0.184 0.175], ...
    'C_gamma', [-0.816 0.816; -0.825 0.825], 'eta', [0.551 0.351], ...
    'U_eta', [-0.449 0.449; -0.649 0.649], 'area_S0', 2.560, 'area_C_gamma', 2.692);
b.status = 'verified';
b.notes = {'The reported values are printed with the sign ''approximately'' (3 digits).', ...
    'The manuscript has no venue yet.', ...
    'The manuscript states no state set; X is the comfort band C.'};
end
