function a = as_abstraction(A, varargin)
%AS_ABSTRACTION The record view of a symbolic abstraction (roadmap M1.1).
%   a = ddma.as_abstraction(A, S) for A = ddma.abstraction(Xedges, Uedges, S, ...) gives the
%   chain T_symb <=_AS T_data <=_AS T_sys of thesis Thm. 3, composed from its two steps
%   (a.steps): the identity between T_data and T_sys (thesis Prop. 15) and cell membership
%   between T_symb and T_data, outputs Y = Q. The second step is two-sided when S is a map
%   from ddma.fit, g = 0 and no assumption box is set (Thm. 3, item 2). An assumption box
%   makes the guarantee conditional and new, unproven (R-0017; clipped successors are not
%   Thm. 3), and a bd_fit map makes it new_unproven (an adaptation of the proof). sys: the concrete system (default: ddma.system_record on the
%   partitioned boxes with the disturbance bounds of S). Nothing is recomputed; the eager
%   arrays of A are not read. For a model of the M1.2 contract (S.successor_box, e.g.
%   ddma.msm_dynamics) it is the single step T_symb <=_AS T_sys, new, unproven (R-0010), as
%   in Python. Each guarantee cites its theory-register IDs in 'results'. a.abstract (T_symb) has the finite dynamics handles
%   enabled(q) and successors(q, p) (M1.1b). With a finite input set (ddma.point_partition,
%   M1.3) the concrete systems have the finite set as inputs, the cell step is one-sided and
%   new, unproven (R-0011), and the interface answers the point. Python
%   SymbolicAbstraction.as_abstraction().
%
%   a = ddma.as_abstraction(bt, 'X0', X0, 'U', U, ...) or ddma.as_abstraction(bt, 'bound', b)
%   for bt = ddma.balanced_truncation(T, k): the abstraction from T to the reduced model, an
%   approximate bisimulation with shared inputs and componentwise precision epsilon (output
%   match 'distance'), R-0030 (new, reviewed); other options go to ddma.peak_error_bound.
%   See ddma.internal.bt_abstraction; Python BalancedTruncation.as_abstraction().
%
%   a = ddma.as_abstraction(E, concrete) for an embedding system E = ddma.embedding_system(F,
%   ...): T_emb <=_AS T_c with output inclusion, witness box_membership and interface
%   input_box (Makdesi et al., IFAC 2026, Def. 1, Prop. 1; with a disturbance set or in
%   continuous time R-0034, new, reviewed). See ddma.internal.embedding_record; Python
%   EmbeddingSystem.as_abstraction(concrete).
%
%   a = ddma.as_abstraction(G) or ddma.as_abstraction(G, sys) for a grid abstraction G of
%   ddma.build_symbolic_abstraction (Reissig et al. 2017), ddma.build_growth_bound_abstraction
%   (Ajeleye et al. 2023), ddma.build_mixed_monotone_abstraction (Coogan and Arcak 2015) or
%   ddma.build_jacobian_bound_abstraction (thesis Ch. 3): the record from the concrete
%   discrete-time system sys (default: an unknown system on G.domain with the input points)
%   to G's finite system, with the feedback refinement relation of Reissig et al. 2017,
%   Def. V.2, and G.guarantee. sys's state space must be G.domain. See
%   ddma.internal.grid_record; Python GridAbstraction.as_abstraction(system).
if isstruct(A) && isfield(A, 'class') && strcmp(A.class, 'EmbeddingSystem')
    a = ddma.internal.embedding_record(A, varargin{:});
    return
end
if isstruct(A) && isfield(A, 'type') && strcmp(A.type, 'balanced_truncation')
    a = ddma.internal.bt_abstraction(A, varargin{:});
    return
end
if isstruct(A) && isfield(A, 'guarantee') && isfield(A, 'method_name')
    % grid abstraction of a growth bound, box image or data-driven growth bound
    a = ddma.internal.grid_record(A, varargin{:});
    return
end
S = varargin{1};
if numel(varargin) >= 2, sys = varargin{2}; else, sys = []; end
THESIS = 'makdesi2023thesis';
Xe = A.Xedges; Ue = A.Uedges;
nx = numel(Xe); nu = ddma.internal.input_dim(A);
lo = cellfun(@(e) e(1), Xe); hi = cellfun(@(e) e(end), Xe);
points = isfield(A, 'Upoints') && ~isempty(A.Upoints);
finite_note = '';
if points
    % finite input set (roadmap M1.3): T_sys and T_data have the finite set as inputs
    Uset = ddma.finite_set(A.Upoints);
    Ue = ddma.point_partition(Uset);
    if isfield(S, 'successor_box')
        finite_note = ['new, unproven (R-0011): abstraction with a finite set of input ' ...
            'points; T_sys has input set U'];
    else
        finite_note = ['new, unproven (R-0011): abstraction with a finite set of input ' ...
            'points; T_sys and T_data have input set U'];
    end
else
    ulo = cellfun(@(e) e(1), Ue); uhi = cellfun(@(e) e(end), Ue);
    Uset = ddma.box(ulo, uhi);
end
W = [];
S = ddma.internal.renamed_fields(S);
if isfield(S, 'w_lo')
    dlo = S.w_lo(:)'; dhi = S.w_hi(:)';
    if isscalar(dlo), dlo = repmat(dlo, 1, nx); dhi = repmat(dhi, 1, nx); end
    W = ddma.uncertainty('support', ddma.box(dlo, dhi));
elseif isfield(S, 'state_space') && isfield(S, 'disturbance')
    W = S.disturbance;  % a system record as the model (e.g. ddma.linear_system): its own W
end
if isempty(sys)
    sys = ddma.system_record('state_space', ddma.box(lo, hi), 'input_space', Uset, ...
        'disturbance', W, 'name', 'T_sys');
end
Q = ddma.index_set(prod(A.shapeX));
cells = ddma.witness('cell_membership', Xe);
sysq = sys; sysq.output_space = Q; sysq.output = cells.abstract_state;
sysq.output_name = 'abstract_state';
% S already contains the disturbance (Delta_data = S + g, thesis Eq. 4.9)
tdata = ddma.system_record('state_space', ddma.box(lo, hi), 'input_space', Uset, ...
    'output_space', Q, 'output', cells.abstract_state, 'name', 'T_data', ...
    'class', 'DataDrivenSystem');
% Thm. 3 is stated for a simulating map of the thesis (ddma.fit); a bd_fit map is an
% adaptation of its proof, and an assumption box clips Delta_symb: both are unproven
is_fit = isfield(S, 'signs') && ~isfield(S, 'method');
adapted = '';
if ~is_fit
    adapted = ['[elementary] the map is not a partitioned simulating map; the proofs of ' ...
        'thesis Prop. 15 and Thm. 3 only use that it contains f + W and is constant on the cells'];
end
st = ''; if ~is_fit, st = 'new_unproven'; end
tdata.output_name = 'abstract_state';
tsymb = ddma.system_record('state_space', Q, 'input_space', ddma.index_set(prod(A.shapeU)), ...
    'name', 'T_symb', 'class', 'GridFiniteSystem');
% finite dynamics capability (M1.1b): enab(q) and Delta(q, p), read from A and S (1-based)
tsymb.enabled = @(q) ddma.internal.symb_dynamics(A, S, 'enabled', q);
tsymb.successors = @(q, p) ddma.internal.symb_dynamics(A, S, 'successors', q, p);
gm = ddma.model_guarantee(S);
eq = ddma.output_match('equal');
env = {};
if ~isempty(A.opts.assumption)
    env = {ddma.assumption('environment', 'statement', ...
        ['the state stays in the assumption box (assume-guarantee contract, ADHS 2021); ' ...
         'not checked by ddma'], 'parameters', struct('lo', A.opts.assumption(1, :), ...
        'hi', A.opts.assumption(2, :)), 'certified', false, ...
        'source', ddma.citation('makdesi2021efficient'))};
end
symb_method = ddma.method_record('ddma.SymbolicAbstraction', {ddma.citation(THESIS, 'Eq. 4.12, 4.13')});
if isfield(S, 'successor_box')
    % model contract (M1.2): no T_data from a partitioned simulating map; the first part
    % of the proof of thesis Thm. 3 uses containment only (Python _is_model branch)
    cr = ddma.relation('alternating_simulation', 'abstract', 'output_match', eq, ...
        'witness', cells, 'interface', ddma.interface('cell_inputs', Ue), 'two_sided', false);
    extra = {};
    if isfield(S, 'msm_dynamics')
        if ~isempty(S.features) && ~isequal(S.features(:)', 1:(nx + nu))
            extra{end + 1} = ddma.assumption('sparsity', 'statement', ...
                'f depends only on the (x, u) coordinates ''features''', ...
                'parameters', struct('features', S.features - 1));
        end
        if ~isempty(S.g_bounds)
            extra{end + 1} = ddma.assumption('known_part', 'statement', ...
                'g_bounds encloses g on every cell pair (4.11)');
        end
    end
    notes = {['new, unproven (R-0010): a model of the successor-box contract gives ' ...
        'T_symb <=_AS T_sys directly']};
    ids = {'R-0010'};
    if points, notes{end + 1} = finite_note; ids{end + 1} = 'R-0011'; end
    if ~isempty(env), notes{end + 1} = box_note(); ids{end + 1} = 'R-0017'; end
    g = ddma.guarantee(rel_claim(cr), 'assumptions', [env, extra], 'sources', ...
        {ddma.citation(THESIS, 'Thm. 3, first part of the proof (adapted)')}, ...
        'status', 'new_unproven', 'depends_on', {gm}, 'note', strjoin(notes, '; '), ...
        'results', ids);
    a = ddma.abstraction_record(sysq, tsymb, cr, {g}, symb_method);
    return
end
ident = ddma.relation('alternating_simulation', 'abstract', 'output_match', eq, ...
    'witness', ddma.witness('identity'), 'interface', ddma.interface('same_input'));
g1 = ddma.guarantee(rel_claim(ident), 'sources', {ddma.citation(THESIS, 'Prop. 15')}, ...
    'depends_on', {gm}, 'status', st, 'note', adapted, 'results', {'R-0001'});
step1 = ddma.abstraction_record(sysq, tdata, ident, {g1}, ...
    ddma.method_record('ddma.DataDrivenSystem', {ddma.citation(THESIS, 'Eq. 4.8, 4.9')}));
g_known = ~isempty(A.opts.g_bounds);
two = is_fit && ~points && ~g_known && isempty(env) && all(S.lower(:) <= S.upper(:));
extra = {};
if ~isequal(A.opts.features(:)', 1:(nx + nu))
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
if points, item = [item, ' (proof adapted)']; end
notes = {}; ids = {'R-0002'};
if ~isempty(adapted), notes{end + 1} = adapted; end
if points, notes{end + 1} = finite_note; ids{end + 1} = 'R-0011'; end
if ~isempty(env), notes{end + 1} = box_note(); ids{end + 1} = 'R-0017'; end
st2 = ''; if ~isempty(notes), st2 = 'new_unproven'; end
g2 = ddma.guarantee(rel_claim(cr), 'assumptions', [env, extra], ...
    'sources', {ddma.citation(THESIS, item)}, 'status', st2, 'note', strjoin(notes, '; '), ...
    'results', ids);
step2 = ddma.abstraction_record(tdata, tsymb, cr, {g2}, symb_method);
a = ddma.compose(step1, step2);
end

function s = box_note()
s = ['new, unproven (R-0017): guarantee with an assumption box; successors are clipped to ' ...
     'the box, so Delta_symb is not (4.13) and thesis Thm. 3 does not apply as stated ' ...
     '(ADHS 2021 only applies it)'];
end

function c = rel_claim(r)
c = ddma.claim('relation_holds', 'relation', r.kind, 'left', r.left);
end
