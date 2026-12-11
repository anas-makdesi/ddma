function check_relation(concrete, abstract, r)
%CHECK_RELATION Side conditions of the relation's kind (internal; Python RelationKind.check).
%   Shared conditions for every kind (Python _generic_check; output match 'inclusion' needs
%   the abstract output space ddma.box_subsets of the concrete one), then the kind's own:
%   (alternating) simulation needs nothing more; feedback refinement (Reissig et al. 2017,
%   Def. V.2) checks the side conditions that do not depend on the dynamics (see
%   check_feedback_refinement below). Other kinds are refused: they cannot be checked yet.
k = ddma.relation_kind(r.kind);
if ~any(strcmp(r.kind, {'simulation', 'alternating_simulation', 'feedback_refinement'}))
    error('ddma:relation', ['the side conditions of ''%s'' are not implemented yet; a ' ...
          'relation of this kind cannot be checked, so it is not built'], r.kind);
end
if k.output_condition && isempty(r.output_match)
    error('ddma:relation', '%s has an output condition: give an output_match', r.kind);
end
if ~k.output_condition && ~isempty(r.output_match)
    error('ddma:relation', '%s has no output condition: output_match must be empty', r.kind);
end
if k.needs_interface && isempty(r.interface)
    error('ddma:relation', '%s refines controllers through an interface: give one', r.kind);
end
if r.precision.delta ~= 0 && ~k.stochastic
    error('ddma:relation', 'delta ~= 0 is only meaningful for a stochastic relation');
end
if ~isempty(r.output_match) && any(strcmp(r.output_match.name, {'equal', 'inclusion'})) && ...
        ~exact_value(r.precision.epsilon)
    error('ddma:relation', 'output match ''%s'' needs epsilon = 0', r.output_match.name);
end
check_precision(r);
if ~isempty(r.output_match) && strcmp(r.output_match.name, 'inclusion')
    % outputs of the two sides live in different sets: points and boxes of points
    if strcmp(r.left, 'abstract'), a = abstract; c = concrete; else, a = concrete; c = abstract; end
    ys = a.output_space;
    if ~(isstruct(ys) && isfield(ys, 'type') && strcmp(ys.type, 'box_subsets') && ...
            ddma.internal.same_set(ys.base, c.output_space))
        error('ddma:relation', ['output match ''inclusion'' needs the abstract output ' ...
              'space to be the boxes (ddma.box_subsets) of the concrete output space']);
    end
elseif k.output_condition && ~ddma.internal.same_set(concrete.output_space, abstract.output_space)
    error('ddma:relation', '%s compares outputs in one common output set', r.kind);
end
if strcmp(r.kind, 'feedback_refinement')
    check_feedback_refinement(concrete, abstract, r);
end
end

function tf = exact_value(e)
if isstruct(e) && strcmp(e.type, 'per_step'), tf = all(cellfun(@exact_value, e.values));
elseif isstruct(e), tf = all(e.lo == 0) && all(e.hi == 0);
else, tf = all(e(:) == 0);
end
end

function check_precision(r)
% The precision value fits the output match (Python _check_precision): an error range only
% with 'deviation', a per-step precision only with 'at_step' (Python only: systems with a
% step counter, so 'at_step' relations are refused here), a vector epsilon only with a
% per-output norm.
m = r.output_match; e = r.precision.epsilon;
if isempty(m), return, end
isps = isstruct(e) && strcmp(e.type, 'per_step');
if isps && ~strcmp(m.name, 'at_step')
    error('ddma:relation', 'a per-step precision needs the output match at_step');
end
if strcmp(m.name, 'at_step')
    error('ddma:relation', ['at_step compares outputs {k, y}: both systems need a step ' ...
          'counter (Python ddma.core.with_step_counter; not in MATLAB yet)']);
end
isr = isstruct(e) && strcmp(e.type, 'error_range');
if strcmp(m.name, 'deviation') && ~isr
    error('ddma:relation', 'a deviation needs an error range');
end
if strcmp(m.name, 'distance')
    if isr
        error('ddma:relation', ['a distance takes a scalar or a vector epsilon, not an ' ...
              'error range (deviation)']);
    end
    if ~isscalar(e) && ~strcmp(m.metric.name, 'norm')
        error('ddma:relation', 'a vector epsilon is a per-output bound: it needs the default norm metric');
    end
end
end

function check_feedback_refinement(concrete, abstract, r)
% Reissig, Weber and Rungger (TAC 2017), Def. V.2, the conditions that do not depend on the
% dynamics (Python _check_feedback_refinement):
% - the concrete system is on the left (S_1 <=_Q S_2, concrete first);
% - U_2 subset of U_1: each abstract input is answered by the interface with ONE concrete
%   input (a point, a one-point finite set or a degenerate box) in concrete.input_space;
%   without an interface the abstract inputs themselves lie in it. A set of several inputs
%   (an input cell) is refused: Def. V.2 needs u_1 = u_2;
% - Q strict: for a cell-membership witness the partition covers the concrete state space.
% Conditions (i) and (ii) involve the transition functions: the guarantee asserts them.
if ~strcmp(r.left, 'concrete')
    error('ddma:relation', 'a feedback refinement relation has the concrete system on the left');
end
U1 = concrete.input_space;
if ~isstruct(U1) || ~isfield(U1, 'contains')
    error('ddma:relation', 'feedback refinement needs a concrete input set with ''contains''');
end
U2 = abstract.input_space;
if ~isstruct(U2) || ~isfield(U2, 'type') || ~any(strcmp(U2.type, {'index_set', 'finite_set'}))
    error('ddma:relation', 'feedback refinement needs an enumerable abstract input set');
end
if strcmp(U2.type, 'index_set')
    if isempty(r.interface)
        error('ddma:relation', ['the abstract inputs are indices: give an interface that ' ...
              'maps them to inputs']);
    end
    elems = num2cell(1:U2.n);
else
    elems = num2cell(U2.points, 2)';
end
for e = 1:numel(elems)
    ua = elems{e};
    uc = ua;
    if ~isempty(r.interface)
        uc = one_input(r.interface.concrete_inputs([], [], ua));
        if isempty(uc)
            error('ddma:relation', ['abstract input %s is answered by several concrete ' ...
                  'inputs: U_a must be a subset of U_c for a feedback refinement (Reissig ' ...
                  'et al. 2017, Def. V.2)'], mat2str(ua));
        end
    end
    try
        inside = all(U1.contains(uc));
    catch err
        error('ddma:relation', 'abstract input %s: %s', mat2str(ua), err.message);
    end
    if ~inside
        error('ddma:relation', ['abstract input %s is not in the concrete input set ' ...
              '(U_a must be a subset of U_c, Reissig et al. 2017, Def. V.2)'], mat2str(ua));
    end
end
w = r.witness;
if isstruct(w) && isfield(w, 'name') && strcmp(w.name, 'cell_membership')
    X1 = concrete.state_space;
    if ~isstruct(X1) || ~isfield(X1, 'lo') || ~isfield(X1, 'hi') || ~isfield(w, 'lo')
        error('ddma:relation', ['cannot check that the cell relation is strict: the ' ...
              'concrete state space and the partition must be box-bounded (lo, hi)']);
    end
    if any(X1.lo(:)' < w.lo) || any(X1.hi(:)' > w.hi)
        error('ddma:relation', ['the cell relation is not strict: the partition does not ' ...
              'cover the concrete state space (restrict the concrete system to the ' ...
              'partitioned box)']);
    end
end
end

function u = one_input(answer)
% The single concrete input of an interface answer, or [] when it is a set of several inputs.
u = [];
if isstruct(answer) && isfield(answer, 'type')
    switch answer.type
        case 'finite_set'
            if size(answer.points, 1) == 1, u = answer.points; end
        case 'box'
            if isequal(answer.lo, answer.hi), u = answer.lo; end
    end
    return
end
u = double(answer(:)');
end
