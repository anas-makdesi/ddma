function m = method_record(name, sources, parameters)
%METHOD_RECORD The method that built a result (roadmap M1.1); Python ddma.core.Method.
%   m = ddma.method_record(name, {citation, ...}, struct(...)).
if nargin < 2, sources = {}; end
if nargin < 3, parameters = struct(); end
m = struct('type', 'method', 'name', name, 'sources', {sources(:)'}, 'parameters', parameters);
end
