function run_core_tests()
%RUN_CORE_TESTS The MATLAB core records equal the Python ones (reference_core.json, M1.1).
%   Run from the matlab/ folder:  addpath tests; run_core_tests
%   Regenerate the reference with  python matlab/tests/make_reference_core.py
here = fileparts(mfilename('fullpath'));
R = jsondecode(fileread(fullfile(here, 'reference_core.json')));
nfail = 0;

% the registry table is the one Python reads
py = fileread(fullfile(here, '..', '..', 'src', 'ddma', 'core', 'relation_kinds.json'));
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
Eb = struct('kind', 'boxes', 'disturbed', true);

cases = {'chain', abstraction_summary(ddma.as_abstraction(A, S));
         'chain_g_assumption', abstraction_summary(ddma.as_abstraction(A_g, S));
         'controller', guarantee_summary(ddma.controller_guarantee(A, S, 'safety'));
         'psm', guarantee_summary(ddma.model_guarantee(S));
         'bdm_growth', guarantee_summary(ddma.model_guarantee(B));
         'estimated', guarantee_summary(ddma.model_guarantee(S_est));
         'monotone_envelope', guarantee_summary(ddma.envelope_guarantee(Em));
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
fr = ddma.relation('feedback_refinement', 'concrete');
gf = ddma.guarantee(ddma.claim('relation_holds', 'relation', 'feedback_refinement', ...
    'left', 'concrete'), 'sources', {ddma.citation('reissig2017feedback')});
nfail = nfail + check(raises(@() ddma.abstraction_record(a.concrete, a.abstract, fr, {gf}, ...
    ddma.method_record('m'))), 'kind without implemented side conditions is refused');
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
    'confidence', a.confidence, 'violation', a.violation), g.assumptions, 'UniformOutput', false);
s = struct('claim', c, 'status', g.status, 'confidence', g.confidence);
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

function tf = raises(f)
try
    f(); tf = false;
catch
    tf = true;
end
end

function f = check(ok, name)
if ok, fprintf('  ok   %s\n', name); f = 0; else, fprintf('  FAIL %s\n', name); f = 1; end
end
