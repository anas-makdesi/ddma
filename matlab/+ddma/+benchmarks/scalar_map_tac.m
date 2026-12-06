function b = scalar_map_tac()
%SCALAR_MAP_TAC A7: monotone map F(z) = 2 (sin z1 + sin z2 + z1 + z2) + w (TAC 2024, eq. (37)).
%   A static map: b.system is a ddma.set_valued_map, b.system.evaluate(Z, W) with Z the
%   K x 2 regressors.
%   Same entry as Python's ddma.benchmarks.get('scalar_map_tac').
B = @ddma.benchmarks.box;
f = @(Z, W) 2 * (sin(Z(:, 1)) + sin(Z(:, 2)) + Z(:, 1) + Z(:, 2)) + W;
b.id = 'scalar_map_tac';
b.catalogue_id = 'A7';
b.title = 'Monotone scalar map (TAC 2024)';
b.system = ddma.set_valued_map(f, B([-pi -pi], [pi pi]), 1, 'disturbance', B(-0.1, 0.1), ...
    'input_names', {'z1', 'z2'}, 'disturbance_names', {'w'});
b.sets = struct('Z', b.system.domain);
b.noise = ddma.benchmarks.noise_view(b.system, 'uniform');
b.spec = struct('kind', 'none', 'sets', struct(), 'formula', '', ...
    'description', 'over-approximation of F (criterion mu)');
b.tags = {'bounded_noise', 'map', 'monotone'};
b.source = struct('key', 'makdesi2024datadriven', 'location', 'Section V-A, eq. (37)', 'notes', '');
b.setup = struct('figure_8', struct('n_data', 1e6, 'K', [30 30], 'c', 0.01), ...
    'experiment_partition_size', struct('n_data', 1e6, 'c', 0.01), 'signs', [1 1]);
b.setup.data_law = 'uniform';
b.reported = struct();
b.status = 'verified';
b.notes = {'The paper reports its results as figures (Figs. 8-10) only.'};
end
