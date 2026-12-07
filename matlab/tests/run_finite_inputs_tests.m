function run_finite_inputs_tests()
%RUN_FINITE_INPUTS_TESTS Finite input sets (roadmap M1.3): ddma.finite_set,
%   ddma.point_partition and point inputs in ddma.abstraction. Done-when: for a model
%   constant in the input inside each cell, the cell centres give the same abstraction as
%   the cells. The counts on the deterministic data below equal the Python ones
%   (tests/test_finite_inputs.py, test_matlab_parity_counts).
%   Run from the matlab/ folder:  addpath tests; run_finite_inputs_tests
nfail = 0;
% ---------------------------------------------------------------- finite_set, point_partition
S = ddma.finite_set([0 1; 2 3; -1 0.5]);
nfail = nfail + check(S.dim == 2 && isequal(S.contains([2 3; 2 3.5]), [true; false]) && ...
    isequal(S.index([-1 0.5; 9 9; 0 1]), [3; 0; 1]), 'finite_set contains and index');
H = S.box_hull();
nfail = nfail + check(isequal(H.lo, [-1 0.5]) && isequal(H.hi, [2 3]), 'finite_set box hull');
nfail = nfail + check(all(S.contains(S.sample(20))), 'finite_set sample');
nfail = nfail + check(raises(@() ddma.finite_set([1; 1])), 'finite_set refuses duplicates');
P = ddma.point_partition([0 0; 1 0.5; 0.2 0.9]);
nfail = nfail + check(P.n_cells == 3 && P.ndim == 2 && isequal(P.index_of([0.2 0.9; 0 0]), [3; 1]), ...
    'point_partition index_of');
nfail = nfail + check(raises(@() P.index_of([0.1 0.1])), 'point_partition refuses other points');
c = P.cell(2);
nfail = nfail + check(strcmp(c.type, 'finite_set') && isequal(c.points, [1 0.5]), 'point_partition cell');
nfail = nfail + check(isequal(P.cells_meeting(ddma.box([0 0], [0.5 1])), [1; 3]), ...
    'point_partition cells_meeting');
% ---------------------------------------------------------------- abstractions
[g1, g2, g3] = ndgrid(linspace(-0.13, 1.07, 9), linspace(-0.11, 1.09, 9), linspace(-0.12, 1.08, 7));
Z = [g1(:), g2(:), g3(:)];
noise = 0.01 * sin(7 * Z(:, 1) + 13 * Z(:, 2) + 29 * Z(:, 3));
Y = [0.3 * Z(:, 1) + 0.2 * Z(:, 2) + 0.25 * Z(:, 3) + noise, 0.3 * Z(:, 2) + 0.2 * Z(:, 3) - noise];
w = 0.01;
Xe = {linspace(0, 1, 8)', linspace(0, 1, 7)'}; Ue = {linspace(0, 1, 6)'};
e = Ue{1}; centres = 0.5 * (e(1:end - 1) + e(2:end));
Pc = ddma.point_partition(centres);
backends = {'matlab'};
if exist('ddma_abs_mex', 'file') == 3, backends{end + 1} = 'mex'; end
S = ddma.fit(Z, Y, [Xe, Ue], -w, w);
for b = 1:numel(backends)
    be = backends{b};
    A = ddma.abstraction(Xe, Ue, S, [], [], [], false, be);
    B = ddma.abstraction(Xe, Pc, S, [], [], [], false, be);
    nfail = nfail + check(same(A, B) && sum(A.enabled(:)) == 184 && ...
        sum(A.last(:) - A.first(:)) == 609, ['centres give the cells'' abstraction, ' be]);
    asm = [Xe{1}(2), -Inf; Xe{1}(end - 1), Inf];
    nfail = nfail + check(same(ddma.abstraction(Xe, Ue, S, [], [], asm, false, be), ...
        ddma.abstraction(Xe, Pc, S, [], [], asm, false, be)), ['with an assumption box, ' be]);
    % g affine in u: the points refine the cells (counts as in Python)
    Bm = [0.25; 0.2];
    G = ddma.affine_bounds(zeros(2), Bm);
    S2 = ddma.fit(Z(:, 1:2), Y - Z(:, 3) * Bm', Xe, -w, w);
    C = ddma.abstraction(Xe, Ue, S2, G, [1 2], [], false, be);
    D = ddma.abstraction(Xe, Pc, S2, G, [1 2], [], false, be);
    both = C.enabled & D.enabled;
    ok = all(D.enabled(C.enabled)) && sum(C.enabled(:)) == 193 && sum(D.enabled(:)) == 201;
    for j = 1:2
        Fc = C.first(:, :, j); Fd = D.first(:, :, j); Lc = C.last(:, :, j); Ld = D.last(:, :, j);
        ok = ok && all(Fd(both) >= Fc(both)) && all(Ld(both) <= Lc(both));
    end
    dC = C.last - C.first; dD = D.last - D.first;
    ok = ok && sum(dC(:)) == 474 && sum(dD(:)) == 407;
    nfail = nfail + check(ok, ['points refine the cells when g depends on u, ' be]);
    % lazy
    L = ddma.abstraction(Xe, Pc, S, [], [], [], true, be);
    nQ = prod(B.shapeX);
    nfail = nfail + check(isequal(ddma.safety(L, true(nQ, 1)), ddma.safety(B, true(nQ, 1))), ...
        ['lazy point abstraction, ' be]);
end
% a model of the contract (M1.2) through the generic path
M = ddma.msm_dynamics(Z, Y, -w, w);
A = ddma.abstraction(Xe, Ue, M); B = ddma.abstraction(Xe, Pc, M);
nfail = nfail + check(all(B.enabled(A.enabled)) && sum(B.enabled(:)) >= sum(A.enabled(:)), ...
    'msm_dynamics with points refines the cells');
nfail = nfail + check(raises(@() ddma.abstraction(Xe, ddma.point_partition([0.5; 1.5]), S)), ...
    'points outside the input box of S are refused');
nfail = nfail + check(raises(@() ddma.abstraction({linspace(0, 1, 8)', linspace(0, 1, 6)'}, Pc, S)), ...
    'state edges must match S');
% ---------------------------------------------------------------- switched system: controller, records
modes = [0; 0.25; 0.5];
Xs = {linspace(0, 1, 21)'};
Ms = ddma.box_dynamics(@(xlo, xhi, ulo, uhi) deal(0.5 * xlo + ulo - w, 0.5 * xhi + uhi + w));
Pm = ddma.point_partition(modes);
As = ddma.abstraction(Xs, Pm, Ms);
safe = ddma.cells_inside(Xs, 0, 0.8);
[dom, allowed] = ddma.safety(As, safe);
ok = any(dom);
for q = find(dom)'
    x = 0.5 * (Xs{1}(q) + Xs{1}(q + 1));
    u = ddma.controller_input(As, allowed, x);
    ur = ddma.controller_input(As, allowed, x, 'random');
    uf = ddma.controller_input(As, allowed, x, 0.3);
    al = modes(allowed(q, :));
    ok = ok && any(modes == u) && any(al == ur) && abs(uf - 0.3) == min(abs(al - 0.3));
end
nfail = nfail + check(ok, 'controller inputs are allowed modes');
a = ddma.as_abstraction(As, Ms);
ans1 = a.relation.interface.concrete_inputs([], 1, 3);
nfail = nfail + check(strcmp(a.concrete.input_space.type, 'finite_set') && ...
    ~a.relation.two_sided && strcmp(a.guarantees{1}.status, 'new_unproven') && ...
    any(strcmp(a.guarantees{1}.results, 'R-0011')) && ...
    strcmp(ans1.type, 'finite_set') && isequal(ans1.points, 0.5), 'record view with points');
sim = @(x, u) 0.5 * x + u + w * (2 * rand() - 1);
rep = ddma.check_relation(a, sim, 'n', 80);
nfail = nfail + check(~rep.refuted && rep.n_moves > 0, 'falsifier: true switched system');
rep = ddma.check_relation(a, @(x, u) 0.5 * x + 2 * u, 'n', 80);
nfail = nfail + check(rep.refuted, 'falsifier: wrong switched system refuted');
c = ddma.refine(allowed, a);
q0 = find(dom, 1); x0 = 0.5 * (Xs{1}(q0) + Xs{1}(q0 + 1));
m = c.start(x0);
[uc, ua] = c.choose(x0, m, 'center');
nfail = nfail + check(any(modes == uc) && uc == modes(ua), 'refined controller picks a mode');
% grid fit through points (T_data has the finite set; cell step unproven)
Sg = ddma.fit([Z(:, 1:2), Z(:, 3) - 0.1], Y, [Xe, {[-0.125; 0.125; 0.375; 0.625]}], -w, w);
ag = ddma.as_abstraction(ddma.abstraction(Xe, Pm, Sg), Sg);
nfail = nfail + check(strcmp(ag.steps{2}.concrete.input_space.type, 'finite_set') && ...
    strcmp(ag.steps{2}.guarantees{1}.status, 'new_unproven') && ~ag.steps{2}.relation.two_sided && ...
    strcmp(ag.steps{2}.guarantees{1}.sources{1}.location, 'Thm. 3, item 1 (proof adapted)') && ...
    isempty(strfind(a.guarantees{1}.note, 'grid cell')), ...
    'record view of a fitted map with points');
if nfail > 0
    error('run_finite_inputs_tests: %d check(s) failed', nfail);
end
fprintf('run_finite_inputs_tests: all checks passed\n');
end

function tf = same(A, B)
tf = isequal(A.enabled, B.enabled) && isequal(A.first, B.first) && isequal(A.last, B.last);
end

function tf = raises(f, id)
%RAISES True if f() raises an error of ddma (identifier 'ddma:...'), or one whose identifier
%   starts with id when given: a typo or a wrong-arity call does not count (M1 review C15).
if nargin < 2, id = 'ddma:'; end
tf = false;
try
    f();
catch err
    tf = strncmp(err.identifier, id, numel(id));
end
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
