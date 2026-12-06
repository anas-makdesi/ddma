function xa = witness_image(w, x)
%WITNESS_IMAGE The abstract state a functional witness relates to x, or [] when x is
%   outside its domain (internal; Python ddma.core.relations.functional_image).
try
    xa = w.abstract_state(x);
catch
    xa = []; return
end
if ~w.contains(x, xa), xa = []; end
end
