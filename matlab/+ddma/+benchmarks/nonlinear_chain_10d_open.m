function b = nonlinear_chain_10d_open()
%NONLINEAR_CHAIN_10D_OPEN A9: open chain of ten coupled units as run (embeddings, Sec. 7.2).
%   Same entry as Python's ddma.benchmarks.get('nonlinear_chain_10d_open'). The input set
%   U = [-0.1, 0.1]^10 is the one of the author's script (not printed).
%   x_0 = x_{N+1} = 0 in place of the ring's wrap-around.
N = 10;
B = @ddma.benchmarks.box;
f = @(X, U, W) 0.5 * X + 0.1 * sin([zeros(size(X, 1), 1), X(:, 1:end - 1)]) ...
    + 0.1 * cos([X(:, 2:end), zeros(size(X, 1), 1)]) + U;
X = B(-2 * ones(1, N), 2 * ones(1, N));
Ubox = B(-0.1 * ones(1, N), 0.1 * ones(1, N));
b.id = 'nonlinear_chain_10d_open';
b.catalogue_id = 'A9';
b.title = 'Open chain of ten coupled nonlinear units (as run)';
names = arrayfun(@(i) sprintf('x%d', i), 1:N, 'UniformOutput', false);
unames = arrayfun(@(i) sprintf('u%d', i), 1:N, 'UniformOutput', false);
b.system = ddma.discrete_time_system(f, X, Ubox, 'state_names', names, 'input_names', unames);
b.sets = struct('X', X, 'U', Ubox, 'X_data', X, 'U_data', Ubox);
b.noise = ddma.benchmarks.noise_view(b.system);
b.spec = struct('kind', 'safety', 'sets', struct('safe', X), 'formula', '', ...
    'description', 'controlled invariant set in X');
b.tags = {'bounded_derivatives', 'nonlinear', 'scalable'};
b.source = struct('key', 'makdesi2026embeddings', 'location', ...
    'Section 7.2, unnumbered equation (open chain, as the code ran it)', 'notes', ...
    ['input set from the author''s script examples/compute_invariance_new_examples.py ' ...
    '(Bounded_Derivatives_Invariant, read 2026-12-06)']);
b.setup = struct('n_data', 1000, 'N', N, 'boundary', 'open', 'derivative_bounds', struct('dfi_dxi', 0.5, ...
    'dfi_dxim1', [-0.1 0.1], 'dfi_dxip1', [-0.1 0.1], 'dfi_dui', 1));
b.reported = struct('time_s_below', 60);
b.status = 'partial';
b.notes = {['The paper prints a ring (indices modulo N). The author''s script uses x_0 = x_{N+1} ' ...
    '= 0 instead: x_1 gets 0.1 sin(0) = 0 from the left and x_N the constant 0.1 cos(0) =' ...
    ' 0.1 from the right; its Jacobian bounds have no wrap-around entries. The published ' ...
    'figure and time come from this model.'], ...
    ['Not printed, from the script: U = [-0.1, 0.1]^10; 1000 data points with x uniform on' ...
    ' X and u uniform on U (seed 42); derivative bounds from the model, not estimated.']};
end
