function name = register_transfer(name, meaning)
%REGISTER_TRANSFER Add a kind of answer that may transfer from the abstract to the concrete
%   system (open list, as in Python ddma.core.register_transfer); meaning says in one
%   sentence what transfers. Re-registering a name with another meaning raises.
if isempty(name) || isempty(meaning)
    error('ddma:relation_kind', 'a transfer needs a name and a meaning');
end
if ~isvarname(name)
    error('ddma:relation_kind', 'a transfer name must be a valid identifier: %s', name);
end
name = ddma.internal.transfer_registry('add', name, meaning);
end
