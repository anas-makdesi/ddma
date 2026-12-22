function k = register_relation_kind(s, replace)
%REGISTER_RELATION_KIND Add a relation kind to the registry (open, as in Python).
%   s has the fields of ddma.relation_kind; it needs at least one source, a usual_left of
%   'concrete' or 'abstract', and transfers drawn from the registered transfers
%   (ddma.register_transfer; built in: 'control', 'verification', 'negative',
%   'control_most_states'). An existing
%   key raises unless replace = true. Optional fields: stochastic (delta > 0 allowed,
%   default false), refine (handle rc = refine(ctrl, a), used by ddma.refine) and play
%   (struct with a handle per value of left, rep = play(a, sim, opts), used by
%   ddma.check_relation). Its side conditions are not implemented in MATLAB, so a relation
%   of a new kind cannot be put in an abstraction record (as for the built-in kinds
%   without checks).
if nargin < 2, replace = false; end
if isfield(ddma.internal.kind_registry('all'), s.key) && ~replace
    error('ddma:relation_kind', 'relation kind ''%s'' is already registered', s.key);
end
if isempty(s.sources), error('ddma:relation_kind', 'a kind needs a citation'); end
if ~any(strcmp(s.usual_left, {'concrete', 'abstract'}))
    error('ddma:relation_kind', 'usual_left must be ''concrete'' or ''abstract''');
end
f = fieldnames(s.transfers);
if ~all(ismember(f, {'concrete', 'abstract'}))
    error('ddma:relation_kind', 'the keys of transfers must be ''concrete'' or ''abstract''');
end
for j = 1:numel(f)
    v = cellstr(s.transfers.(f{j}));
    known = fieldnames(ddma.internal.transfer_registry('all'));
    if ~all(ismember(v, known))
        error('ddma:relation_kind', 'transfers must be drawn from %s (ddma.register_transfer adds one)', ...
              strjoin(known', ', '));
    end
end
if isfield(s, 'partial') && s.partial
    for j = 1:numel(f)  % a partial kind says nothing about the states it leaves out (R-0094)
        if any(ismember(cellstr(s.transfers.(f{j})), {'control', 'verification', 'negative'}))
            error('ddma:relation_kind', ['a partial kind cannot transfer ''control'', ' ...
                  '''verification'' or ''negative''']);
        end
    end
end
k = ddma.internal.kind_registry('add', s);
end
