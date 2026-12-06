function a = assumption(name, varargin)
%ASSUMPTION One assumption a guarantee rests on (roadmap M1.1); Python ddma.core.Assumption.
%   a = ddma.assumption(name, 'statement', s, 'origin', 'given'|'estimated', 'parameters',
%   struct(...), 'certified', true, 'confidence', 1, 'violation', 0, 'source', citation).
%   certified = false (estimated with no formal bound, or an unchecked environment
%   assumption) makes every guarantee that rests on it conditional.
d = struct('statement', '', 'origin', 'given', 'parameters', struct(), 'certified', true, ...
           'confidence', 1, 'violation', 0, 'source', []);
o = ddma.internal.name_values(d, varargin);
if ~any(strcmp(o.origin, {'given', 'estimated'}))
    error('ddma:assumption', 'origin must be ''given'' or ''estimated''');
end
if o.confidence < 0 || o.confidence > 1 || o.violation < 0 || o.violation > 1
    error('ddma:assumption', 'confidence and violation must lie in [0, 1]');
end
a = struct('type', 'assumption', 'name', name, 'statement', o.statement, ...
           'origin', o.origin, 'parameters', o.parameters, 'certified', logical(o.certified), ...
           'confidence', double(o.confidence), 'violation', double(o.violation), ...
           'source', o.source, 'id', ddma.internal.next_id());
end
