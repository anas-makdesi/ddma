function xa = witness_image(w, x)
%WITNESS_IMAGE The abstract state a functional witness relates to x, or [] when x is
%   outside its domain (internal; Python ddma.core.relation.relations.functional_image). A column
%   state is read as a row; errors other than "outside the box" are raised.
if isnumeric(x) && iscolumn(x) && numel(x) > 1, x = x'; end
try
    xa = w.abstract_state(x);
catch err
    if ~strcmp(err.identifier, 'ddma:locate'), rethrow(err); end
    xa = []; return
end
if ~w.contains(x, xa), xa = []; end
end
