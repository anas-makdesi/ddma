function a = as_abstraction(A, S, sys)
%AS_ABSTRACTION The record view of a symbolic abstraction (roadmap M1.1).
%   a = ddma.as_abstraction(A, S) for A = ddma.abstraction(Xedges, Uedges, S, ...) gives the
%   chain T_symb <=_AS T_data <=_AS T_sys of thesis Thm. 3, composed from its two steps
%   (a.steps): the identity between T_data and T_sys (thesis Prop. 15) and cell membership
%   between T_symb and T_data, outputs Y = Q. The second step is two-sided when S is a map
%   from ddma.fit, g = 0 and no assumption box is set (Thm. 3, item 2); an assumption box
%   makes the guarantee conditional. sys: the concrete system (default: ddma.system_record on the
%   partitioned boxes with the disturbance bounds of S). Nothing is recomputed; the eager
%   arrays of A are not read. Python SymbolicAbstraction.as_abstraction().
THESIS = 'makdesi2023thesis';
Xe = A.Xedges; Ue = A.Uedges;
nx = numel(Xe);
lo = cellfun(@(e) e(1), Xe); hi = cellfun(@(e) e(end), Xe);
ulo = cellfun(@(e) e(1), Ue); uhi = cellfun(@(e) e(end), Ue);
dlo = S.d_lo(:)'; dhi = S.d_hi(:)';
if isscalar(dlo), dlo = repmat(dlo, 1, nx); dhi = repmat(dhi, 1, nx); end
W = ddma.uncertainty('support', ddma.box(dlo, dhi));
if nargin < 3 || isempty(sys)
    sys = ddma.system_record('state_space', ddma.box(lo, hi), 'input_space', ddma.box(ulo, uhi), ...
        'disturbance', W, 'name', 'T_sys');
end
Q = ddma.index_set(prod(A.shapeX));
cells = ddma.witness('cell_membership', Xe);
sysq = sys; sysq.output_space = Q; sysq.output = cells.abstract_state;
sysq.output_name = 'abstract_state';
tdata = ddma.system_record('state_space', ddma.box(lo, hi), 'input_space', ddma.box(ulo, uhi), ...
    'output_space', Q, 'output', cells.abstract_state, 'disturbance', sys.disturbance, ...
    'name', 'T_data', 'class', 'DataDrivenSystem');
tdata.output_name = 'abstract_state';
tsymb = ddma.system_record('state_space', Q, 'input_space', ddma.index_set(prod(A.shapeU)), ...
    'name', 'T_symb', 'class', 'FiniteSystem');
gm = ddma.model_guarantee(S);
eq = ddma.output_match('equal');
ident = ddma.relation('alternating_simulation', 'abstract', 'output_match', eq, ...
    'witness', ddma.witness('identity'), 'interface', ddma.interface('same_input'));
g1 = ddma.guarantee(rel_claim(ident), 'sources', {ddma.citation(THESIS, 'Prop. 15')}, ...
    'depends_on', {gm});
step1 = ddma.abstraction_record(sysq, tdata, ident, {g1}, ...
    ddma.method_record('ddma.DataDrivenSystem', {ddma.citation(THESIS, 'Eq. 4.8, 4.9')}));
g_known = ~isempty(A.opts.g_bounds);
env = {};
if ~isempty(A.opts.assumption)
    env = {ddma.assumption('environment', 'statement', ...
        ['the state stays in the assumption box (assume-guarantee contract, ADHS 2021); ' ...
         'not checked by ddma'], 'parameters', struct('lo', A.opts.assumption(1, :), ...
        'hi', A.opts.assumption(2, :)), 'certified', false, ...
        'source', ddma.citation('makdesi2021efficient'))};
end
two = isfield(S, 'signs') && ~isfield(S, 'method') && ~g_known && isempty(env);
extra = {};
if ~isequal(A.opts.features(:)', 1:(nx + numel(Ue)))
    extra{end + 1} = ddma.assumption('sparsity', 'statement', ...
        'f depends only on the (x, u) coordinates ''features''', ...
        'parameters', struct('features', A.opts.features - 1));
end
if g_known
    extra{end + 1} = ddma.assumption('known_part', 'statement', ...
        'g_bounds encloses g on every cell pair (4.11)');
end
cr = ddma.relation('alternating_simulation', 'abstract', 'output_match', eq, ...
    'witness', cells, 'interface', ddma.interface('cell_inputs', Ue), 'two_sided', two);
if two, item = 'Thm. 3, item 2'; else, item = 'Thm. 3, item 1'; end
note = '';
if ~isempty(env), note = 'assume-guarantee: holds for runs that respect the environment assumption'; end
g2 = ddma.guarantee(rel_claim(cr), 'assumptions', [env, extra], ...
    'sources', {ddma.citation(THESIS, item)}, 'note', note);
step2 = ddma.abstraction_record(tdata, tsymb, cr, {g2}, ...
    ddma.method_record('ddma.SymbolicAbstraction', {ddma.citation(THESIS, 'Eq. 4.12, 4.13')}));
a = ddma.compose(step1, step2);
end

function c = rel_claim(r)
c = ddma.claim('relation_holds', 'relation', r.kind, 'left', r.left);
end
