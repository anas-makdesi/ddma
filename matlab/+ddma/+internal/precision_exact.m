function tf = precision_exact(p)
%PRECISION_EXACT True when a precision's epsilon means equal outputs (at every step); delta
%   is not read (internal; Python Precision.exact without delta). Works for structs built by
%   ddma.precision and for plain {epsilon, delta} structs.
tf = value_exact(p.epsilon);
end

function tf = value_exact(e)
if isstruct(e) && strcmp(e.type, 'per_step'), tf = all(cellfun(@value_exact, e.values));
elseif isstruct(e), tf = all(e.lo == 0) && all(e.hi == 0);
else, tf = all(e(:) == 0);
end
end
