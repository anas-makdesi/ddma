function b = nonlinear_chain_10d()
%NONLINEAR_CHAIN_10D A9: ring of ten coupled nonlinear units (embeddings paper, Sec. 7.2).
%   Same entry as Python's ddma.benchmarks.get('nonlinear_chain_10d'). The input set is not
%   stated in the source, so U is unbounded.
N = 10;
B = @ddma.benchmarks.box;
f = @(X, U, W) 0.5 * X + 0.1 * sin(circshift(X, 1, 2)) + 0.1 * cos(circshift(X, -1, 2)) + U;
X = B(-2 * ones(1, N), 2 * ones(1, N));
b.id = 'nonlinear_chain_10d';
b.catalogue_id = 'A9';
b.title = 'Ring of ten coupled nonlinear units';
names = arrayfun(@(i) sprintf('x%d', i), 1:N, 'UniformOutput', false);
unames = arrayfun(@(i) sprintf('u%d', i), 1:N, 'UniformOutput', false);
b.system = ddma.discrete_time_system(f, X, B(-inf(1, N), inf(1, N)), 'state_names', names, ...
    'input_names', unames);
b.sets = struct('X', X, 'U', B(-inf(1, N), inf(1, N)), 'X_data', X);
b.noise = ddma.benchmarks.noise_view(b.system);
b.spec = struct('kind', 'safety', 'sets', struct('safe', X), 'formula', '', ...
    'description', 'controlled invariant set in X');
b.tags = {'bounded_derivatives', 'nonlinear', 'scalable'};
b.source = struct('key', 'makdesi2026embeddings', 'location', 'Section 7.2, unnumbered equation', ...
    'notes', '');
b.setup = struct('n_data', 1000, 'N', N, 'derivative_bounds', struct('dfi_dxi', 0.5, ...
    'dfi_dxim1', [-0.1 0.1], 'dfi_dxip1', [-0.1 0.1], 'dfi_dui', 1));
b.reported = struct('time_s_below', 60);
b.status = 'partial';
b.notes = {['The input set is not stated in the paper; U is unbounded here, so the entry ' ...
    'cannot draw data or inputs until the input set is known.']};
end
