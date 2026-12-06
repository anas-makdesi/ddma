function b = scalar_map_thesis()
%SCALAR_MAP_THESIS A7: map F(z) = cos z1 + 0.5 cos z2 + w with bounded derivatives (thesis, eq. (3.36)).
%   A static map: b.system is a ddma.set_valued_map, b.system.evaluate(Z, W) with Z the
%   K x 2 regressors.
%   Same entry as Python's ddma.benchmarks.get('scalar_map_thesis').
B = @ddma.benchmarks.box;
f = @(Z, W) cos(Z(:, 1)) + 0.5 * cos(Z(:, 2)) + W;
b.id = 'scalar_map_thesis';
b.catalogue_id = 'A7';
b.title = 'Bounded-derivative scalar map (thesis)';
b.system = ddma.set_valued_map(f, B([-pi -pi], [pi pi]), 1, 'disturbance', B(-0.1, 0.1), ...
    'input_names', {'z1', 'z2'}, 'disturbance_names', {'w'});
b.sets = struct('Z', b.system.domain);
b.noise = ddma.benchmarks.noise_view(b.system, 'uniform');
b.spec = struct('kind', 'none', 'sets', struct(), 'formula', '', ...
    'description', 'over-approximation of F (criterion mu)');
b.tags = {'bounded_derivatives', 'bounded_noise', 'map'};
b.source = struct('key', 'makdesi2023thesis', 'location', 'Section 3.4, eq. (3.36)', 'notes', '');
b.setup = struct('figure_3_5', struct('n_data', 1e7, 'K', [50 50], 'c', 0.01), ...
    'J_lo', [-1 -0.5], 'J_hi', [1 0.5]);
b.setup.data_law = 'uniform';
b.reported = struct();
b.status = 'verified';
b.notes = {['The Jacobian bounds J_lo, J_hi are the exact bounds of the derivatives of ' ...
    'eq. (3.36) (|sin| <= 1), as used by reproductions/thesis_ch3.py.'], ...
    'The thesis reports its results as figures (Figs. 3.5-3.9) only.'};
end
