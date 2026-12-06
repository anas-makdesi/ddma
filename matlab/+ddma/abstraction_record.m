function a = abstraction_record(concrete, abstract, relation, guarantees, method, steps)
%ABSTRACTION_RECORD Concrete system, abstract system, optional relation, guarantees (M1.1).
%   a = ddma.abstraction_record(concrete, abstract, relation, {g, ...}, method, {steps})
%   with relation = [] when the method states no system relation. Checks, as the Python
%   ddma.core.Abstraction: at least one guarantee; with a relation, a guarantee with claim
%   'relation_holds' and the relation's side conditions (one common output set, ...);
%   without one, a guarantee of another claim or a composed chain (steps).
%   (ddma.abstraction builds the symbolic abstraction itself; ddma.as_abstraction gives its
%   record.)
if nargin < 6, steps = {}; end
if isempty(guarantees), error('ddma:abstraction', 'an abstraction needs a guarantee'); end
kinds = cellfun(@(g) g.claim.kind, guarantees, 'UniformOutput', false);
if ~isempty(relation)
    ok = cellfun(@(g) strcmp(g.claim.kind, 'relation_holds') && ...
        strcmp(g.claim.relation, relation.kind) && strcmp(g.claim.left, relation.left), guarantees);
    if ~any(ok)
        error('ddma:abstraction', 'a relation needs a guarantee with claim relation_holds');
    end
    ddma.internal.check_relation(concrete, abstract, relation);
elseif isempty(steps) && all(strcmp(kinds, 'relation_holds'))
    error('ddma:abstraction', 'an abstraction without a relation needs another claim');
end
a = struct('type', 'abstraction', 'concrete', concrete, 'abstract', abstract, ...
           'relation', relation, 'guarantees', {guarantees(:)'}, 'method', method, ...
           'steps', {steps(:)'});
end
