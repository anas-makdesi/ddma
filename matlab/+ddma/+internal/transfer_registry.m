function out = transfer_registry(action, name, meaning)
%TRANSFER_REGISTRY Registered kinds of answer that transfer from the abstract to the
%   concrete system (internal): ('all') or ('add', name, meaning). Python
%   ddma.core.relations.transfers / register_transfer.
persistent T
if isempty(T)
    T = struct('control', 'an abstract controller refines to a concrete one', ...
        'verification', 'properties of all behaviours of the abstraction hold for the concrete system', ...
        'negative', 'no abstract controller means no concrete controller', ...
        'control_most_states', ['an abstract controller works from most states of a cell or from most first states, ' ...
        'for the moves the coverage of the relation covers'], ...
        'control_with_probability', ['an abstract controller refines to a concrete one that ' ...
        'succeeds with a bounded probability, never for sure'], ...
        'verification_with_probability', ['a bound on the probability that the abstract system ' ...
        'violates a property gives one for the concrete system']);
end
switch action
    case 'all'
        out = T;
    case 'add'
        if isfield(T, name) && ~strcmp(T.(name), meaning)
            error('ddma:relation_kind', 'transfer ''%s'' is already registered with another meaning', name);
        end
        T.(name) = meaning;
        out = name;
end
end
