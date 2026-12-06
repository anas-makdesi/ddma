function m = output_match(name)
%OUTPUT_MATCH Condition (ii) of a relation (roadmap M1.1). Only 'equal' exists yet
%   (H_c(x_c) = H_a(x_a), thesis Def. 10, 11); Python ddma.core.Equal.
if ~strcmp(name, 'equal'), error('ddma:output_match', 'unknown output match ''%s''', name); end
m = struct('type', 'output_match', 'name', name);
m.matches = @(yl, yr) isequal(yl, yr);
end
