function a = compose(inner, outer)
%COMPOSE The abstraction from inner.concrete to outer.abstract (roadmap M1.1).
%   Needs inner.abstract to be outer.concrete (same class, name, state, input, initial and
%   output sets, time domain, disturbance and measurement noise). The relation
%   comes from the composition rule of the kind (alternating simulation: Tabuada 2009,
%   Prop. 4.23, exact relations with one common output set) or is [] (mixed kinds report
%   no single relation). Python ddma.core.compose.
ia = inner.abstract; oc = outer.concrete;
ss = @ddma.internal.same_set;
if ~(strcmp(ia.class, oc.class) && strcmp(ia.name, oc.name) && ss(ia.state_space, oc.state_space) ...
        && ss(ia.output_space, oc.output_space) && strcmp(ia.output_name, oc.output_name) ...
        && ss(field_or_empty(ia, 'input_space'), field_or_empty(oc, 'input_space')) ...
        && ss(field_or_empty(ia, 'initial'), field_or_empty(oc, 'initial')) ...
        && ss(field_or_empty(ia, 'time'), field_or_empty(oc, 'time')) ...
        && same_uncertainty(field_or_empty(ia, 'disturbance'), field_or_empty(oc, 'disturbance')) ...
        && same_uncertainty(field_or_empty(ia, 'measurement_noise'), ...
                            field_or_empty(oc, 'measurement_noise')))
    error('ddma:compose', 'compose needs inner.abstract to be outer.concrete');
end
deps = [inner.guarantees, outer.guarantees];
r = [];
r1 = inner.relation; r2 = outer.relation;
if ~isempty(r1) && ~isempty(r2) && strcmp(r1.kind, r2.kind)
    k = ddma.relation_kind(r1.kind);
    if isstruct(k.compose) && strcmp(k.compose.rule, 'alternating_simulation')
        r = compose_alternating(inner, outer);
    end
end
m = ddma.method_record('ddma.core.compose', {}, ...
    struct('inner', inner.method.name, 'outer', outer.method.name));
if isempty(r)
    a = ddma.abstraction_record(inner.concrete, outer.abstract, [], deps, m, {inner, outer});
    return
end
k = ddma.relation_kind(r.kind);
g = ddma.guarantee(ddma.claim('relation_holds', 'relation', r.kind, 'left', r.left), ...
    'sources', k.compose.sources, 'depends_on', deps, ...
    'note', 'composition of the relations of the two steps', 'results', k.compose.results);
a = ddma.abstraction_record(inner.concrete, outer.abstract, r, {g}, m, {inner, outer});
end

function r = compose_alternating(inner, outer)
r = [];
r1 = inner.relation; r2 = outer.relation;
if ~strcmp(r1.left, 'abstract') || ~strcmp(r2.left, 'abstract'), return, end
exact = @(p) all(p.epsilon(:) == 0) && p.delta == 0;
if ~exact(r1.precision) || ~exact(r2.precision), return, end
Y = inner.concrete.output_space;
ss = @ddma.internal.same_set;
if ~(ss(Y, inner.abstract.output_space) && ss(Y, outer.concrete.output_space) && ...
        ss(Y, outer.abstract.output_space)), return, end
if ~strcmp(r1.output_match.name, 'equal') || ~strcmp(r2.output_match.name, 'equal'), return, end
% interfaces: same_input is a unit; other pairs have no composition yet
if strcmp(r1.interface.name, 'same_input'), f = r2.interface;
elseif strcmp(r2.interface.name, 'same_input'), f = r1.interface;
else, return
end
% witnesses: identity is a unit; two functional witnesses compose
if isempty(r1.witness) || isempty(r2.witness), w = [];
elseif strcmp(r1.witness.name, 'identity'), w = r2.witness;
elseif strcmp(r2.witness.name, 'identity'), w = r1.witness;
else, w = ddma.witness('composed', r1.witness, r2.witness);
end
r = ddma.relation(r1.kind, 'abstract', 'output_match', ddma.output_match('equal'), ...
    'precision', ddma.precision(), 'witness', w, 'interface', f, 'two_sided', false);
end

function v = field_or_empty(s, f)
if isfield(s, f), v = s.(f); else, v = []; end
end

function tf = same_uncertainty(a, b)
% Same disturbance or noise record, as Python: both empty, or the same support set (a bare
% set counts as its own support) and equal distributions.
if isempty(a) || isempty(b), tf = isempty(a) && isempty(b); return, end
[sa, da] = support_of(a); [sb, db] = support_of(b);
tf = ddma.internal.same_set(sa, sb) && isequal(da, db);
end

function [s, d] = support_of(u)
s = u; d = [];
if isstruct(u) && isfield(u, 'type') && strcmp(u.type, 'uncertainty')
    s = u.support; d = u.distribution;
end
end
