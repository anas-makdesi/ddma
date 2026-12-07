function S = temporal_specification(props, varargin)
%TEMPORAL_SPECIFICATION A specification over named sets (roadmap MS.1).
%   S = ddma.temporal_specification(props, 'formula', f) or (..., 'automaton', A): props is
%   a struct of named sets (field = proposition name); f is LTL text in Spot's syntax or a
%   tree from ddma.ltl_parse; A is an automaton from ddma.hoa_read, HOA text or a file
%   name. Options 'name' and 'description' are free text. Every proposition of the formula
%   and the automaton must name a set. Fields: propositions, formula, nnf, literals (of the
%   NNF), automaton, atoms, name, description. Shortcuts:
%     ddma.temporal_specification('safety', safe)            G safe
%     ddma.temporal_specification('reach_avoid', target, avoid)   !avoid U (target & !avoid)
%   Labels of a grid: ddma.cell_labels(edges, S.propositions, S.atoms). Same as the Python
%   ddma.core.TemporalSpecification.
if ischar(props)
    switch props
        case 'safety'
            S = ddma.temporal_specification(struct('safe', varargin{1}), ...
                'formula', 'G safe', 'name', 'safety');
        case 'reach_avoid'
            S = ddma.temporal_specification(struct('target', varargin{1}, 'avoid', varargin{2}), ...
                'formula', '!avoid U (target & !avoid)', 'name', 'reach_avoid');
        otherwise
            error('ddma:temporal_specification', 'unknown shortcut ''%s''', props);
    end
    return
end
o = ddma.internal.name_values(struct('formula', [], 'automaton', [], 'name', '', ...
    'description', ''), varargin);
f = o.formula;
if ischar(f), f = ddma.ltl_parse(f); end
A = o.automaton;
if ischar(A), A = ddma.hoa_read(A); end
if isempty(f) && isempty(A)
    error('ddma:temporal_specification', 'a specification needs a formula or an automaton');
end
atoms = {};
if ~isempty(f), atoms = ddma.ltl_atoms(f); end
if ~isempty(A), atoms = unique([atoms, A.aps]); end
missing = atoms(~isfield(props, atoms));
if ~isempty(missing)
    error('ddma:temporal_specification', 'propositions without a named set: %s', ...
        sprintf('%s ', missing{:}));
end
S = struct('propositions', props, 'name', o.name, 'description', o.description);
S.atoms = atoms(:)';
S.formula = f;
S.automaton = A;
if isempty(f)
    S.nnf = []; S.literals = {};
else
    S.nnf = ddma.ltl_nnf(f);
    S.literals = ddma.ltl_literals(S.nnf);
end
end
