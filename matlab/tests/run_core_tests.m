function run_core_tests()
%RUN_CORE_TESTS The MATLAB core records equal the Python ones (reference_core.json, M1.1).
%   Run from the matlab/ folder:  addpath tests; run_core_tests
%   Regenerate the reference with  python matlab/tests/make_reference_core.py
here = fileparts(mfilename('fullpath'));
R = jsondecode(fileread(fullfile(here, 'reference_core.json')));
nfail = 0;

% the registry table is the one Python reads
py = fileread(fullfile(here, '..', '..', 'src', 'ddma', 'core', 'relation', 'relation_kinds.json'));
ml = fileread(fullfile(here, '..', '+ddma', 'relation_kinds.json'));
nfail = nfail + check(strcmp(py, ml), 'relation_kinds.json identical in both languages');
k = ddma.relation_kind('alternating_simulation');
nfail = nfail + check(isequal(k.transfers.abstract, {'control'}) && ...
    isequal(k.transfers.concrete, {'negative'}), 'transfers depend on the side');

% the same small example as make_reference_core.py (records do not depend on data values)
rng_state = rand('state'); rand('state', 0); %#ok<RAND>
X = rand(400, 2); U = rand(400, 1); rand('state', rng_state); %#ok<RAND>
Xn = 0.5 * X + 0.3 * [U, U] + 0.05;
Xe = {linspace(0, 1, 5)', linspace(0, 1, 4)'}; Ue = {linspace(0, 1, 3)'};
edges = [Xe, Ue];
S = ddma.fit([X, U], Xn, edges, [0, 0], [0.01, 0.01]);
A = ddma.abstraction(Xe, Ue, S);
G = ddma.affine_bounds(0.1 * eye(2), zeros(2, 1));
A_g = ddma.abstraction(Xe, Ue, S, G, [], [0.25, -Inf; 1, Inf]);
B = ddma.bd_fit([X, U], Xn, edges, [0 0 0; 0 0 0], [1 0 1; 0 1 1], [0, 0], [0.01, 0.01], 'growth');
S_est = S;
S_est.assumption_records = ddma.estimated_bounds_assumptions(1000, 0.01, 2, ...
    zeros(2, 3), ones(2, 3), [0.01, 0.01]);
Em = struct('kind', 'monotone', 'state_signs', [1 1], 'input_signs', 1, 'u_lo', 0, 'u_hi', 1);
Ef = Em; Ef.input_signs = -1;
S_flip = ddma.fit([X, U], Xn, edges, [0, 0], [0.01, 0.01], [1 0 1; 0 1 -1]);
Eb = struct('kind', 'boxes', 'disturbed', true);

cases = {'chain', abstraction_summary(ddma.as_abstraction(A, S));
         'chain_g_assumption', abstraction_summary(ddma.as_abstraction(A_g, S));
         'controller', guarantee_summary(ddma.controller_guarantee(A, S, 'safety'));
         'psm', guarantee_summary(ddma.model_guarantee(S));
         'bdm_growth', guarantee_summary(ddma.model_guarantee(B));
         'estimated', guarantee_summary(ddma.model_guarantee(S_est));
         'monotone_envelope', guarantee_summary(ddma.envelope_guarantee(Em));
         'monotone_envelope_flipped', guarantee_summary(ddma.envelope_guarantee(Ef));
         'psm_flipped', guarantee_summary(ddma.model_guarantee(S_flip));
         'reach_avoid', guarantee_summary(ddma.controller_guarantee(A, S, 'reach_avoid'));
         'embedding_envelope', guarantee_summary(ddma.envelope_guarantee(Eb))};
for c = 1:size(cases, 1)
    [ok, where] = same(R.(cases{c, 1}), cases{c, 2}, cases{c, 1});
    nfail = nfail + check(ok, [cases{c, 1} ' ' where]);
end

% the chain reports what M1.1 asks: kind, direction, witness, assumptions
a = ddma.as_abstraction(A, S);
nfail = nfail + check(strcmp(a.relation.kind, 'alternating_simulation') && ...
    strcmp(a.relation.left, 'abstract') && strcmp(a.relation.witness.name, 'cell_membership'), ...
    'chain kind, left, witness');
nfail = nfail + check(isequal(ddma.overall_confidence(a), 1) && ~ddma.is_conditional(a), ...
    'given assumptions: confidence 1');
nfail = nfail + check(isempty(ddma.overall_confidence(ddma.model_guarantee(S_est))), ...
    'estimated bounds: conditional, no number');
x = [0.3, 0.7];
nfail = nfail + check(a.relation.witness.abstract_state(x) == ...
    ddma.flat_index(A.shapeX, ddma.locate(Xe, x)), 'witness maps a state to its cell');
% union bound over certified confidences
g1 = ddma.guarantee(ddma.claim('value_bounds'), 'confidence', 0.95, 'sources', {ddma.citation('k')});
g2 = ddma.guarantee(ddma.claim('value_bounds'), 'confidence', 0.9, 'depends_on', {g1});
nfail = nfail + check(abs(ddma.overall_confidence(g2) - 0.85) < 1e-12, 'union bound');
% a bd_fit map gives the chain, marked new and unproven (adaptation of Thm. 3's proof)
ab = ddma.as_abstraction(ddma.abstraction(Xe, Ue, B), B);
nfail = nfail + check(strcmp(ab.steps{2}.guarantees{1}.status, 'new_unproven') && ...
    strcmp(ab.guarantees{1}.status, 'new_unproven') && ~ab.steps{2}.relation.two_sided, ...
    'bd_fit chain is unproven and one-sided');
nfail = nfail + check(raises(@() ddma.guarantee(ddma.claim('x'), 'sources', ...
    {ddma.citation('k')}, 'depends_on', {ddma.guarantee(ddma.claim('y'))}, 'status', 'published')), ...
    'published over an unproven step raises');
% an edited copy of an assumption is a new record (not merged with the original)
a0 = ddma.assumption('w', 'confidence', 1); a1 = a0; a1.certified = false;
ge = ddma.guarantee(ddma.claim('value_bounds'), 'assumptions', {a0, a1});
nfail = nfail + check(ddma.is_conditional(ge), 'edited copy keeps its own certified flag');
nfail = nfail + check(raises(@() ddma.register_relation_kind(ddma.relation_kind('simulation'))), ...
    'registering an existing kind raises');
% refusals
nfail = nfail + check(raises(@() ddma.relation('nope', 'abstract')), 'unknown kind raises');
nfail = nfail + check(raises(@() ddma.relation('simulation', 'left')), 'bad side raises');
nfail = nfail + check(raises(@() ddma.guarantee(ddma.claim('x'), 'status', 'published')), ...
    'published without a source raises');
fr = ddma.relation('upper_simulation', 'abstract', 'output_match', ddma.output_match('equal'));
gf = ddma.guarantee(ddma.claim('relation_holds', 'relation', 'upper_simulation', ...
    'left', 'abstract'), 'sources', {ddma.citation('reissig2017feedback')});
nfail = nfail + check(raises_msg(@() ddma.abstraction_record(a.concrete, a.abstract, fr, ...
    {gf}, ddma.method_record('m')), 'not implemented'), ...
    'kind without implemented side conditions is refused');
fr = ddma.relation('feedback_refinement', 'concrete');
gf = ddma.guarantee(ddma.claim('relation_holds', 'relation', 'feedback_refinement', ...
    'left', 'concrete'), 'sources', {ddma.citation('reissig2017feedback')});
nfail = nfail + check(raises_msg(@() ddma.abstraction_record(a.concrete, a.abstract, fr, ...
    {gf}, ddma.method_record('m')), 'give an interface'), ...
    'feedback refinement with index inputs and no interface is refused');
% M1 review fixes (C5, C8, C9, C10): input checks as in Python
st = a.steps;
ch = ddma.compose(st{1}, st{2});
ok_compose = isequal(ch.relation.kind, 'alternating_simulation');
st2 = st{2}; st2.concrete.input_space = ddma.box(10, 20);
nfail = nfail + check(ok_compose && raises(@() ddma.compose(st{1}, st2)), ...
    'compose refuses a middle system with another input space');
st2 = st{2}; st2.concrete.disturbance = ddma.uncertainty('support', ddma.box(-5, 5));
nfail = nfail + check(raises(@() ddma.compose(st{1}, st2)), ...
    'compose refuses a middle system with another disturbance');
% F-613: x+ = 0.5 x + u and x+ = 2 x + u are two systems, although their sets agree
lin = @(a) ddma.linear_system(a, 1, ddma.box(-9, 9), ddma.box(-1, 1));
same_in = ddma.relation('alternating_simulation', 'abstract', ...
    'output_match', ddma.output_match('equal'), 'witness', ...
    ddma.witness('identity'), 'interface', ddma.interface('same_input'));
gs = ddma.guarantee(ddma.claim('relation_holds', 'relation', 'alternating_simulation', ...
    'left', 'abstract'), 'sources', {ddma.citation('tabuada2009verification')});
self = @(T) ddma.abstraction_record(T, T, same_in, {gs}, ddma.method_record('m'));
nfail = nfail + check(raises_msg(@() ddma.compose(self(lin(0.5)), self(lin(2))), ...
    'differ in: A'), 'compose refuses two linear middle systems with other matrices');
ch = ddma.compose(self(lin(0.5)), self(lin(0.5)));
nfail = nfail + check(strcmp(ch.relation.kind, 'alternating_simulation'), ...
    'compose accepts a linear middle system built twice');
own = @(h) struct('type', 'own', 'dim', 1, 'radius', 1, 'contains', h);
nfail = nfail + check(~ddma.internal.same_set(own(@(x) x < 1), own(@(x) x < 5)), ...
    'sets of an own type with different handles are told apart');
two = @(hi) ddma.union_set({ddma.box(0, 1), ddma.box(3, hi)});
nfail = nfail + check(ddma.internal.same_set(two(4), two(4)) ...
    && ~ddma.internal.same_set(two(4), two(5)), 'unions are compared member by member');
nonlin = @(f) ddma.discrete_time_system(f, ddma.box(-9, 9), ddma.box(-1, 1));
f1 = @(x, u, w) sin(x) + u; f2 = @(x, u, w) 2 * sin(x) + u;
nfail = nfail + check(raises_msg(@() ddma.compose(self(nonlin(f1)), self(nonlin(f2))), ...
    'differ in: dynamics'), 'compose refuses two nonlinear middle systems');
ch = ddma.compose(self(nonlin(f1)), self(nonlin(f1)));
nfail = nfail + check(strcmp(ch.relation.kind, 'alternating_simulation'), ...
    'compose accepts a nonlinear middle system with one function');
ctsys = @(f) ddma.continuous_time_system(f, ddma.box(-9, 9), ddma.box(-1, 1));
nfail = nfail + check(raises_msg(@() ddma.compose(self(ctsys(f1)), self(ctsys(f2))), ...
    'differ in: vector_field'), 'compose refuses two continuous-time middle systems');
Bx = ddma.box([0 0], [1 1]);
nfail = nfail + check(raises(@() Bx.contains(0.5)) && raises(@() Bx.contains([0.5 0.5 9 9])) ...
    && isequal(Bx.contains([0.5 0.5; 2 0]), [true; false]), 'box contains checks the dimension');
Fs = ddma.finite_set([0.5 0.5; 1 2]);
nfail = nfail + check(raises(@() Fs.contains(0.5)) && Fs.contains([1 2]), ...
    'finite_set contains checks the dimension');
nfail = nfail + check(raises(@() ddma.box(NaN, 1)) && raises(@() ddma.box(0, NaN)), ...
    'box rejects NaN bounds');
nfail = nfail + check(raises(@() ddma.assumption('x', 'confidence', NaN)) && ...
    raises(@() ddma.assumption('x', 'violation', NaN)) && ...
    raises(@() ddma.guarantee(ddma.claim('x'), 'confidence', NaN)) && ...
    raises(@() ddma.precision(0, NaN)), 'NaN confidence, violation or delta raises');
% M1.1b: refine and the relation falsifier, on grid data both languages rebuild
nfail = nfail + refine_falsify_tests(R.refine_falsify);
if nfail, error('%d core test(s) failed', nfail); end
fprintf('all core tests passed\n');
end

function s = citations(C)
s = cellfun(@(c) struct('key', c.key, 'location', c.location), C);
end

function s = guarantee_summary(g)
c = struct('kind', g.claim.kind);
if isfield(g.claim, 'relation'), c.relation = g.claim.relation; c.left = g.claim.left; end
if isfield(g.claim, 'specification'), c.specification = g.claim.specification; end
A = cellfun(@(a) struct('name', a.name, 'origin', a.origin, 'certified', a.certified, ...
    'confidence', a.confidence, 'violation', a.violation, 'results', {a.results}), ...
    g.assumptions, 'UniformOutput', false);
s = struct('claim', c, 'status', g.status, 'confidence', g.confidence);
s.results = g.results;
s.sources = cellfun(@(x) struct('key', x.key, 'location', x.location), g.sources, ...
    'UniformOutput', false);
s.assumptions = A;
s.depends_on = cellfun(@guarantee_summary, g.depends_on, 'UniformOutput', false);
s.conditional = ddma.is_conditional(g);
s.overall_confidence = ddma.overall_confidence(g);
end

function s = abstraction_summary(a)
s = struct('concrete', sys_summary(a.concrete), 'abstract', sys_summary(a.abstract));
r = a.relation;
if isempty(r)
    s.relation = [];
else
    s.relation = struct('kind', r.kind, 'left', r.left, 'output_match', r.output_match.name, ...
        'witness', r.witness.name, 'interface', r.interface.name, 'two_sided', r.two_sided, ...
        'delta', r.precision.delta);
end
s.guarantees = cellfun(@guarantee_summary, a.guarantees, 'UniformOutput', false);
s.method = a.method.name;
s.steps = cellfun(@abstraction_summary, a.steps, 'UniformOutput', false);
s.conditional = ddma.is_conditional(a);
s.overall_confidence = ddma.overall_confidence(a);
end

function s = sys_summary(t)
s = struct('class', t.class, 'name', t.name, 'output_n', t.output_space.n);
end

function [ok, where] = same(e, a, where)
% e: decoded JSON (expected); a: MATLAB summary (cells for lists)
ok = true;
if isstruct(e) && numel(e) ~= 1 || iscell(e)
    n = numel(e);
    if ~iscell(a) || numel(a) ~= n, ok = false; where = [where ': list length']; return, end
    for k = 1:n
        if iscell(e), ek = e{k}; else, ek = e(k); end
        [ok, where2] = same(ek, a{k}, sprintf('%s{%d}', where, k));
        if ~ok, where = where2; return, end
    end
    return
end
if isstruct(e)
    if iscell(a) && numel(a) == 1, a = a{1}; end
    if ~isstruct(a), ok = false; where = [where ': not a struct']; return, end
    f = fieldnames(e);
    for k = 1:numel(f)
        if ~isfield(a, f{k}), ok = false; where = [where '.' f{k} ' missing']; return, end
        [ok, where2] = same(e.(f{k}), a.(f{k}), [where '.' f{k}]);
        if ~ok, where = where2; return, end
    end
    return
end
if isempty(e)
    ok = isempty(a);
elseif ischar(e)
    ok = ischar(a) && strcmp(e, a);
elseif islogical(e) || isnumeric(e)
    ok = (isnumeric(a) || islogical(a)) && numel(a) == numel(e) && ...
        all(abs(double(a(:)) - double(e(:))) <= 1e-12);
end
if ~ok, where = [where ': value differs']; end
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

function tf = raises_msg(f, part)
%RAISES_MSG True if f() raises a ddma error whose message contains part.
tf = false;
try
    f();
catch err
    tf = strncmp(err.identifier, 'ddma:', 5) && ~isempty(strfind(err.message, part));
end
end

function f = check(ok, name)
if ok, fprintf('  ok   %s\n', name); f = 0; else, fprintf('  FAIL %s\n', name); f = 1; end
end

function nfail = refine_falsify_tests(E)
nfail = 0;
g = linspace(0, 1, 15); gu = linspace(0, 1, 5);
[G1, G2, G3] = ndgrid(g, g, gu);
Z = [G1(:), G2(:), G3(:)];
Y = 0.5 * Z(:, 1:2) + 0.2 * Z(:, [3 3]) + 0.25;
Xe = {linspace(0, 1, 9)', linspace(0, 1, 9)'}; Ue = {linspace(0, 1, 4)'};
S = ddma.fit(Z, Y, [Xe, Ue], [0, 0], [0.01, 0.01]);
A = ddma.abstraction(Xe, Ue, S);
a = ddma.as_abstraction(A, S);
[~, allowed] = ddma.safety(A, true(prod(A.shapeX), 1));
rc = ddma.refine(allowed, a);
q = linspace(-0.05, 1.05, 9);
P = zeros(81, 2); k = 0;
for i = 1:9, for j = 1:9, k = k + 1; P(k, :) = [q(i), q(j)]; end, end
u = -ones(81, 1); same_as_ctrl = true;
for k = 1:81
    v = rc.choose(P(k, :), [], 'center');
    if ~isempty(v), u(k) = v; end
    same_as_ctrl = same_as_ctrl && isequal(v, ddma.controller_input(A, allowed, P(k, :)));
end
nfail = nfail + check(rc.static && max(abs(u - E.inputs(:))) < 1e-12, 'refined inputs equal Python');
nfail = nfail + check(same_as_ctrl, 'static refinement equals ddma.controller_input');
[ok, where] = same(E.guarantee, guarantee_summary(rc.guarantee), 'refine.guarantee');
nfail = nfail + check(ok, where);
off = {'falsify_true', 0.255; 'falsify_wrong', 0.4};
for c = 1:2
    o = off{c, 2};
    rep = ddma.check_relation(a, @(x, u) 0.5 * x + 0.2 * u(1) + o, 'states', P);
    e = E.(off{c, 1}); v = rep.n_violations;
    got = [rep.n_pairs, rep.n_moves, rep.skipped, v.output, v.start, v.move, v.not_enabled, rep.refuted];
    want = [e.n_pairs, e.n_moves, e.skipped, e.output, e.start, e.move, e.not_enabled, e.refuted];
    nfail = nfail + check(isequal(got, want), [off{c, 1} ' counts equal Python']);
end
% a counterexample is genuine: its successor is in no successor cell of (x_a, u_a)
rep = ddma.check_relation(a, @(x, u) 0.5 * x + 0.2 * u(1) + 0.4, 'states', P);
c1 = rep.counterexamples(1);
qn = ddma.internal.witness_image(a.relation.witness, c1.x_c_next);
nfail = nfail + check(isempty(qn) || ~any(a.abstract.successors(c1.x_a, c1.u_a) == qn), ...
    'counterexample is genuine');
% code-review fixes: column states, a lazy controller, a finite simulation toy
v = rc.choose([0.5; 0.5], [], 'center');
nfail = nfail + check(isequal(v, ddma.controller_input(A, allowed, [0.5, 0.5])), 'column state');
rep = ddma.check_relation(a, @(x, u) (0.5 * x + 0.2 * u(1) + 0.255)', 'states', [0.5 0.5]);
nfail = nfail + check(~rep.refuted && rep.n_moves > 0, 'column successor is one state');
Al = ddma.abstraction(Xe, Ue, S, [], [], [], true);
[~, al] = ddma.safety(Al, true(prod(Al.shapeX), 1));
rl = ddma.refine(al, ddma.as_abstraction(Al, S));
same_lazy = true;
for k = 1:81
    same_lazy = same_lazy && isequal(rl.choose(P(k, :), [], 'center'), rc.choose(P(k, :), [], 'center'));
end
nfail = nfail + check(same_lazy, 'lazy controller refines to the same inputs');
nfail = nfail + check(raises(@() ddma.refine(allowed(1:end - 1, :), a)), 'wrong-size controller refused');
par = struct('type', 'witness', 'name', 'parity');
par.abstract_state = @(x) mod(x - 1, 2) + 1; par.contains = @(xc, xa) mod(xc - 1, 2) + 1 == xa;
Sc = ddma.system_record('state_space', ddma.index_set(4), 'input_space', ddma.index_set(2), ...
    'output_space', ddma.index_set(1), 'output', @(x) 1, 'name', 'T_c');
Sa = ddma.system_record('state_space', ddma.index_set(2), 'input_space', ddma.index_set(2), ...
    'output_space', ddma.index_set(1), 'output', @(x) 1, 'name', 'T_a');
Sa.enabled = @(q) [1 2]; Sa.successors = @(q, p) 3 - q;
srel = ddma.relation('simulation', 'concrete', 'output_match', ddma.output_match('equal'), 'witness', par);
gs = ddma.guarantee(ddma.claim('relation_holds', 'relation', 'simulation', 'left', 'concrete'));
sa = ddma.abstraction_record(Sc, Sa, srel, {gs}, ddma.method_record('toy'));
rep = ddma.check_relation(sa, @(x, u) mod(x, 4) + 1, 'n', 20, 'concrete_inputs', 2);
nfail = nfail + check(~rep.refuted && rep.n_moves == 40, 'finite simulation toy holds');
Sa.successors = @(q, p) q;
sb = ddma.abstraction_record(Sc, Sa, srel, {gs}, ddma.method_record('toy'));
rep = ddma.check_relation(sb, @(x, u) mod(x, 4) + 1, 'n', 20);
nfail = nfail + check(rep.n_violations.move == 20, 'finite simulation toy refuted');
% refusals: a lower abstraction (concrete on the left) only transfers the negative answer
low = a; low.relation.left = 'concrete';
nfail = nfail + check(raises(@() ddma.refine(allowed, low)), 'lower abstraction refused');
nfail = nfail + check(raises(@() ddma.check_relation(low, @(x, u) x)), 'falsifier refuses lower');
nor = a; nor.relation = [];
nfail = nfail + check(raises(@() ddma.refine(allowed, nor)), 'no relation refused');
% ddma's cells but a relation asserted by hand (not the thesis Thm. 3 chain): R-0013
gh = ddma.guarantee(ddma.claim('relation_holds', 'relation', 'alternating_simulation', ...
    'left', 'abstract'), 'sources', {ddma.citation('tabuada2009verification', 'Def. 4.19')});
hand = a; hand.guarantees = {gh};
rh = ddma.refine(allowed, hand);
nfail = nfail + check(rh.static && strcmp(rh.guarantee.status, 'new_unproven') && ...
    any(strcmp(rh.guarantee.results, 'R-0013')), 'hand-asserted cells: static refinement is R-0013');
nfail = nfail + check(strcmp(rc.guarantee.status, 'published') && ...
    ~any(strcmp(rc.guarantee.results, 'R-0013')), 'thesis Thm. 3 cells: static refinement published');
% dynamic refinement through a non-functional witness (toy finite systems)
pairs = [0 0; 0 1; 1 1; 2 0; 3 1] + 1;   % 1-based (concrete, abstract)
w = struct('type', 'witness', 'name', 'pairs');
w.contains = @(xc, xa) any(pairs(:, 1) == xc & pairs(:, 2) == xa);
Tc = ddma.system_record('state_space', ddma.index_set(4), 'input_space', ddma.index_set(2), ...
    'output_space', ddma.index_set(1), 'output', @(x) 1, 'name', 'T_c');
Ta = ddma.system_record('state_space', ddma.index_set(2), 'input_space', ddma.index_set(2), ...
    'output_space', ddma.index_set(1), 'output', @(x) 1, 'name', 'T_a');
Ta.enabled = @(q) [1 2]; Ta.successors = @(q, p) [1 2];
rel = ddma.relation('alternating_simulation', 'abstract', 'output_match', ...
    ddma.output_match('equal'), 'witness', w, 'interface', ddma.interface('same_input'));
gt = ddma.guarantee(ddma.claim('relation_holds', 'relation', rel.kind, 'left', rel.left));
toy = ddma.abstraction_record(Tc, Ta, rel, {gt}, ddma.method_record('toy'));
rd = ddma.refine(struct('allowed_inputs', @(q) q), toy);
m = rd.start(1); [u1, ua] = rd.choose(1, m, 'center');
nfail = nfail + check(~rd.static && m == 1 && u1 == 1 && ua == 1 && rd.update(m, ua, 2) == 2, ...
    'dynamic refinement tracks the abstract state');
sim = @(x, u) mod(x - 1 + u, 4) + 1;   % 1-based version of (x + 1 + u) mod 4, u in {1, 2}
rep = ddma.check_relation(toy, sim, 'states', (1:4)');
nfail = nfail + check(~rep.refuted && rep.n_pairs == 4 && rep.n_moves == 8, 'toy relation holds');
Ta.successors = @(q, p) q;
bad = ddma.abstraction_record(Tc, Ta, rel, {gt}, ddma.method_record('toy'));
rb = ddma.refine(struct('allowed_inputs', @(q) q), bad);
nfail = nfail + check(raises(@() rb.update(rb.start(3), 1, 4)), 'update without a related successor raises');
rep = ddma.check_relation(bad, sim, 'states', (1:4)');
nfail = nfail + check(rep.refuted, 'toy wrong relation refuted');
% M1 review D5: delta, refinement and the falsifier are hooks of the relation kind
ks = ddma.relation_kind('alternating_simulation');
kst = ddma.relation_kind('stochastic_simulation');
nfail = nfail + check(~ks.stochastic && kst.stochastic, 'stochastic flag read from the table');
ddma.register_transfer('test_probability', 'a probability bound transfers');
kn = ks; kn.key = 'test_hooked';
kn.transfers = struct('abstract', {{'control', 'test_probability'}}, 'concrete', {{}});
kn.refine = @(c, a) 'refined';
kn.play = struct('abstract', @(a, sim, o) struct('refuted', false, 'custom', true));
ddma.register_relation_kind(kn, true);
hk = toy; hk.relation.kind = 'test_hooked';
nfail = nfail + check(strcmp(ddma.refine(1, hk), 'refined'), 'a registered kind brings its refinement rule');
rh = ddma.check_relation(hk, sim);
nfail = nfail + check(rh.custom, 'a registered kind brings its falsifier');
kb = kn; kb.key = 'test_bad'; kb.transfers = struct('abstract', {{'nope'}}, 'concrete', {{}});
nfail = nfail + check(raises(@() ddma.register_relation_kind(kb), 'ddma:relation_kind'), ...
    'a transfer that is not registered is refused');
kp = ddma.relation_kind('pac_alternating_simulation');  % holds for most states only (R-0097)
nfail = nfail + check(kp.partial && ~ks.partial && isequal(kp.transfers.abstract, {'control_most_states'}), ...
    'a partial kind transfers no answer for every state');
kr = ddma.relation_kind('probabilistic_alternating_simulation');  % random systems (R-0096)
nfail = nfail + check(isequal(kr.transfers.abstract, {'control_with_probability'}) && ...
    isequal(kst.transfers.abstract, {'control_with_probability'}), 'a random kind transfers no sure answer');
kj = ddma.relation_kind('stochastic_simulation_function');  % continuous time (R-0110)
nfail = nfail + check(kj.stochastic && isequal(kj.transfers.concrete, {'verification_with_probability'}), ...
    'stochastic simulation function transfers verification with a probability');
kp.key = 'test_partial'; kp.transfers = struct('abstract', {{'control'}}, 'concrete', {{}});
nfail = nfail + check(raises(@() ddma.register_relation_kind(kp), 'ddma:relation_kind'), ...
    'a partial kind cannot transfer control');
nfail = nfail + check(raises(@() ddma.register_transfer('control', 'other'), 'ddma:relation_kind'), ...
    'a built-in transfer keeps its meaning');
nfail = nfail + check(raises(@() ddma.register_transfer('pctl-bound', 'a bound'), 'ddma:relation_kind'), ...
    'a transfer name must be an identifier');
end
