function run_model_contract_tests()
%RUN_MODEL_CONTRACT_TESTS The model contract (roadmap M1.2): a model with successor_box
%   reaches ddma.abstraction, and the minimal simulating map (ddma.msm_dynamics) gives the
%   same abstraction as ddma.fit of the same data on the same partition, with g, with
%   sign patterns, with features, eager and lazy. Python: tests/test_model_contract.py.
%   Run from the matlab/ folder:  addpath tests; run_model_contract_tests
nfail = 0;
rng_state = rand('state'); rand('state', 1); %#ok<RAND>
K = 300;
Z = -0.1 + 1.2 * rand(K, 3);
Z(1:100, :) = round(Z(1:100, :) * 10) / 10;   % some points on cell edges
Y = [0.3 * Z(:, 1) - 0.2 * Z(:, 2), 0.3 * Z(:, 2) + 0.2 * Z(:, 3)] + 0.02 * (rand(K, 2) - 0.5);
rand('state', rng_state); %#ok<RAND>
w = 0.01;
Xe = {linspace(0, 1, 7)', linspace(0, 1, 6)'}; Ue = {linspace(0, 1, 5)'};
edges = [Xe, Ue];
G = ddma.affine_bounds(0.5 * eye(2), [0.1; 0.1]);
patterns = {ones(2, 3), [1 -1 0; 0 1 1]};
for s = 1:2
    for withg = 0:1
        g = []; if withg, g = G; end
        S = ddma.fit(Z, Y, edges, -w, w, patterns{s});
        M = ddma.msm_dynamics(Z, Y, -w, w, patterns{s}, g);
        A = ddma.abstraction(Xe, Ue, S, g);
        B = ddma.abstraction(Xe, Ue, M);
        name = sprintf('signs %d, g %d', s, withg);
        nfail = nfail + check(mean(A.enabled(:)) > 0 && mean(A.enabled(:)) < 1 && ...
            isequal(A.enabled, B.enabled) && isequal(A.first, B.first) && ...
            isequal(A.last, B.last), ['msm abstraction equals fit abstraction, ' name]);
        nQ = prod(A.shapeX);
        d1 = ddma.safety(A, true(nQ, 1));
        Bl = ddma.abstraction(Xe, Ue, M, [], [], [], true);
        d2 = ddma.safety(Bl, true(nQ, 1));
        nfail = nfail + check(isequal(d1, d2), ['lazy msm safety equals fit safety, ' name]);
    end
    % the box hull on the cells is sigma(q) (TAC 2024, Sec. II-C, eq. (11))
    shape = ddma.grid_shape(edges);
    [zlo, zhi] = ddma.cell_bounds(edges, ddma.all_subs(shape));
    [lo, hi] = ddma.msm_box_bounds(Z, Y, -w, w, zlo, zhi, patterns{s});
    nfail = nfail + check(isequal(lo, S.lower) && isequal(hi, S.upper), ...
        sprintf('msm_box_bounds on cells equals ddma.fit, signs %d', s));
end
% features: f does not depend on x_2
Yf = repmat(0.3 * Z(:, 1) + 0.1 * Z(:, 3), 1, 2);
S = ddma.fit(Z(:, [1 3]), Yf, edges([1 3]), 0, w);
M = ddma.msm_dynamics(Z(:, [1 3]), Yf, 0, w, [], [], [1 3]);
A = ddma.abstraction(Xe, Ue, S, [], [1 3]);
B = ddma.abstraction(Xe, Ue, M);
nfail = nfail + check(any(A.enabled(:)) && isequal(A.enabled, B.enabled) && ...
    isequal(A.first, B.first) && isequal(A.last, B.last), 'features');
% a user model, records and the falsifier
M = ddma.msm_dynamics(Z, Y, -w, w);
U = ddma.box_dynamics(M.successor_box, 'copy');
C = ddma.abstraction(Xe, Ue, U);
B = ddma.abstraction(Xe, Ue, M);
nfail = nfail + check(isequal(B.first, C.first) && isequal(B.enabled, C.enabled), ...
    'box_dynamics reaches the abstraction');
gu = ddma.model_guarantee(U); gm = ddma.model_guarantee(M);
nfail = nfail + check(strcmp(gu.status, 'new_unproven') && strcmp(gm.status, 'published') ...
    && strcmp(gm.sources{1}.location, 'Thm. 1'), 'model guarantees');
a = ddma.as_abstraction(B, M);
nfail = nfail + check(strcmp(a.relation.kind, 'alternating_simulation') && ...
    strcmp(a.relation.left, 'abstract') && strcmp(a.guarantees{1}.status, 'new_unproven') ...
    && isempty(a.steps), 'msm record is the single unproven step');
raised = false;
try
    ddma.abstraction(Xe, Ue, M, G);
catch
    raised = true;
end
nfail = nfail + check(raised, 'g_bounds with a successor_box model is refused');
% review fixes: a bare struct with successor_box; assumptions of msm_dynamics with g, features
Sb = struct('successor_box', M.successor_box);
ab = ddma.as_abstraction(ddma.abstraction(Xe, Ue, Sb), Sb);
nfail = nfail + check(strcmp(ab.guarantees{1}.status, 'new_unproven'), 'bare successor_box struct');
Mg = ddma.msm_dynamics(Z(:, [1 3]), Yf, 0, w, [], G, [1 3]);
ag = ddma.as_abstraction(ddma.abstraction(Xe, Ue, Mg), Mg);
nm = cellfun(@(x) x.name, ag.guarantees{1}.assumptions, 'UniformOutput', false);
nfail = nfail + check(any(strcmp(nm, 'sparsity')) && any(strcmp(nm, 'known_part')), ...
    'msm record lists sparsity and known_part');
Un = ddma.box_dynamics(M.successor_box, 'msm');
gn = ddma.model_guarantee(Un);
nfail = nfail + check(strcmp(gn.status, 'new_unproven'), 'a user model named msm stays unproven');
% falsifier: data of x+ = 0.5 x + 0.2 u + 0.2 + w, w in [0, w]
rand('state', 2); %#ok<RAND>
Zt = rand(2000, 3);
Yt = 0.5 * Zt(:, 1:2) + 0.2 * Zt(:, [3 3]) + 0.2 + w * rand(2000, 2);
rand('state', rng_state); %#ok<RAND>
Mt = ddma.msm_dynamics(Zt, Yt, 0, w);
at = ddma.as_abstraction(ddma.abstraction(Xe, Ue, Mt), Mt);
rep = ddma.check_relation(at, @(x, u) 0.5 * x + 0.2 * u(1) + 0.2 + w / 2, 'n', 60);
nfail = nfail + check(~rep.refuted && rep.n_moves > 0, 'falsifier: true system not refuted');
rep = ddma.check_relation(at, @(x, u) 0.5 * x + 0.2 * u(1) + 0.35, 'n', 60);
nfail = nfail + check(rep.refuted, 'falsifier: wrong system refuted');
if nfail > 0
    error('run_model_contract_tests: %d check(s) failed', nfail);
end
fprintf('run_model_contract_tests: all checks passed\n');
end

function n = check(ok, name)
if ok
    fprintf('  ok    %s\n', name);
    n = 0;
else
    fprintf('  FAIL  %s\n', name);
    n = 1;
end
end
