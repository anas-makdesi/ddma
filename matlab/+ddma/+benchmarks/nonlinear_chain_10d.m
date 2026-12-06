function b = nonlinear_chain_10d()
%NONLINEAR_CHAIN_10D A9: ring of ten coupled nonlinear units, as printed (embeddings paper, Sec. 7.2).
%   Same entry as Python's ddma.benchmarks.get('nonlinear_chain_10d'). The input set
%   U = [-0.1, 0.1]^10 is the one of the author's script (not printed).
N = 10;
B = @ddma.benchmarks.box;
f = @(X, U, W) 0.5 * X + 0.1 * sin(circshift(X, 1, 2)) + 0.1 * cos(circshift(X, -1, 2)) + U;
X = B(-2 * ones(1, N), 2 * ones(1, N));
Ubox = B(-0.1 * ones(1, N), 0.1 * ones(1, N));
b.id = 'nonlinear_chain_10d';
b.catalogue_id = 'A9';
b.title = 'Ring of ten coupled nonlinear units';
names = arrayfun(@(i) sprintf('x%d', i), 1:N, 'UniformOutput', false);
unames = arrayfun(@(i) sprintf('u%d', i), 1:N, 'UniformOutput', false);
b.system = ddma.discrete_time_system(f, X, Ubox, 'state_names', names, 'input_names', unames);
b.sets = struct('X', X, 'U', Ubox, 'X_data', X, 'U_data', Ubox);
b.noise = ddma.benchmarks.noise_view(b.system);
b.spec = struct('kind', 'safety', 'sets', struct('safe', X), 'formula', '', ...
    'description', 'controlled invariant set in X');
b.tags = {'bounded_derivatives', 'nonlinear', 'scalable'};
b.source = struct('key', 'makdesi2026embeddings', 'location', ...
    'Section 7.2, unnumbered equation', 'notes', ...
    ['input set from the author''s script examples/compute_invariance_new_examples.py ' ...
    '(Bounded_Derivatives_Invariant, read 2026-12-06)']);
b.setup = struct('n_data', 1000, 'N', N, 'boundary', 'ring', 'derivative_bounds', struct('dfi_dxi', 0.5, ...
    'dfi_dxim1', [-0.1 0.1], 'dfi_dxip1', [-0.1 0.1], 'dfi_dui', 1));
b.reported = struct();
b.status = 'partial';
b.notes = {['The model as printed (indices modulo N, a ring). The paper''s code ran an open chain' ...
    ' with zero boundary values instead: that model is nonlinear_chain_10d_open, which ' ...
    'carries the reported numbers.'], ...
    ['The input set U = [-0.1, 0.1]^10 is not stated in the paper; it is the one of the ' ...
    'author''s script (input_bounds), read 2026-12-06.']};
end
