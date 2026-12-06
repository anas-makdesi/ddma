function b = acc3d_tac()
%ACC3D_TAC A3: cruise control with an unknown monotone part (TAC 2024, Sec. V-B, eq. (38)).
%   Same entry as Python's ddma.benchmarks.acc3d_tac; see its docstring for the equations.
T0 = 0.7; M = 1370; F0 = 51; F1 = 1.2567; F2 = 0.4342; WB = 2; K = 50; c = 0.005;
B = @ddma.benchmarks.box;
A = [1 T0 -T0; 0 1 0; 0 0 1];
g = @(X, U) X * A';
gam = @(u, v) u - (F0 + F1 * v + F2 * v.^2) / M;
f = @(X, U, W) X * A' + [zeros(size(X, 1), 1), gam(U(:, 1), X(:, 2)) * T0, W(:, 1) * T0];
lo = [-50 0 5]; hi = [-5 30 25];
a1 = lo + c * (hi - lo); aK = hi - c * (hi - lo);
X = B(lo, hi);
Ubox = B(-3, 3);
b.id = 'acc3d_tac';
b.catalogue_id = 'A3';
b.title = 'Cruise control with an unknown monotone part';
b.system = ddma.discrete_time_system(f, X, Ubox, 'disturbance', B(-WB, WB), 'known_part', g, ...
    'state_names', {'d', 'v_f', 'v_l'}, 'input_names', {'u'}, 'disturbance_names', {'w'});
b.sets = struct('X', X, 'U', Ubox, 'X_data', X, 'U_data', Ubox);
b.noise = ddma.benchmarks.noise_view(b.system, 'uniform');
b.spec = struct('kind', 'assume_guarantee', 'sets', struct( ...
    'assumption', B([-inf -inf a1(3)], [inf inf aK(3)]), ...
    'guarantee', B([a1(1:2) -inf], [aK(1:2) inf])), 'formula', '', ...
    'description', 'contract (39): if v_l stays in its bounds, keep v_f and d in theirs');
b.tags = {'bounded_noise', 'known_part', 'monotone', 'nonlinear', 'polynomial'};
b.source = struct('key', 'makdesi2024datadriven', 'location', 'Section V-B, eq. (38), contract (39)', ...
    'notes', ['also thesis Section 4.5.1 [makdesi2023thesis]; friction values from ' ...
    '[nilsson2016correct]']);
b.setup = struct('n_data', 1e6, 'K', K, 'c', c, ...
    'signs_unknown_part', 'gamma increasing in u, decreasing in v_f', ...
    'parameters', struct('T0', T0, 'M_C', M, 'f0', F0, 'f1', F1, 'f2', F2));
b.setup.data_law = 'uniform';
b.reported = struct('time_fit_s', 0.633);
b.status = 'verified';
b.notes = {'Eq. (38) prints v_l(l) in the first line; read as v_l(k).', ...
    ['The paper uses the change of variable v_f'' = -v_f; the entry keeps v_f and ' ...
    'records the decreasing dependence instead.'], ...
    ['Reused with a 20 x 20 x 20 grid and 1e4 samples in [makdesi2026rectangular], ' ...
    'Section VII-C (not part of this entry).']};
end
