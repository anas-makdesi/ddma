function b = acc2d_l4dc()
%ACC2D_L4DC A1: cruise control, leader at constant speed (L4DC 2021, Sec. 5.1, eq. (4)).
%   Same entry as Python's ddma.benchmarks.acc2d_l4dc; see its docstring for the equations.
VC = 20; T0 = 0.1; M = 1370; F0 = 52; F1 = 1.2567; F2 = 0.4342; G = 9.82;
B = @ddma.benchmarks.box;
f = @(X, U, W) [X(:, 1) + (X(:, 2) - VC) * T0, ...
    X(:, 2) + (U(:, 1) - (F0 + F1 * X(:, 2) + F2 * X(:, 2).^2) / M) * T0];
safe = B([10 19], [30 21]);
Ubox = B(-0.4 * G, 0.4 * G);
b.id = 'acc2d_l4dc';
b.catalogue_id = 'A1';
b.title = 'Cruise control, leader at constant speed';
b.system = ddma.benchmarks.make_system(f, 'discrete', 2, 1, 0, ...
    'state_names', {{'d', 'v'}}, 'input_names', {{'u'}});
b.sets = struct('X', safe, 'U', Ubox, 'X_data', safe, 'U_data', Ubox);
b.noise = ddma.benchmarks.make_noise();
b.spec = struct('kind', 'safety', 'sets', struct('safe', safe), 'formula', '', ...
    'description', 'keep d in [10, 30] m and v in [19, 21] m/s');
b.tags = {'deterministic', 'monotone', 'nonlinear', 'polynomial'};
b.source = struct('key', 'makdesi2021datadriven', 'location', 'Section 5.1, eq. (4)', ...
    'notes', 'friction values from [nilsson2016correct]');
b.setup = struct('n_data', 300, ...
    'partition', 'induced by the data (one breakpoint per sample coordinate)', ...
    'parameters', struct('v_c', VC, 'T0', T0, 'M', M, 'f0', F0, 'f1', F1, 'f2', F2));
b.reported = struct('time_abstraction_s', 923, 'time_invariant_s', 341);
b.status = 'partial';
b.notes = {['The input set is not stated in the paper. U = [-0.4 g, 0.4 g] with g = 9.82 is ' ...
    'taken from the original experiment script, as in reproductions/l4dc_acc.py.'], ...
    'Times reported with MATLAB R2020b on a 2.9 GHz Intel Core i7.'};
end
