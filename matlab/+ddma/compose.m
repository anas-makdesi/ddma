function a = compose(inner, outer, varargin)
%COMPOSE The abstraction from inner.concrete to outer.abstract (roadmap M1.1).
%   ddma.compose(inner, outer, 'strict', false) keeps a chain that no rule covers as a
%   record without relation (default true: such a chain is refused with an error, as in
%   Python; docs/getting-started/chaining.md). MATLAB has the alternating-simulation rule
%   only; Python also composes simulation and feedback refinement steps and records
%   chained guarantees for mixed kinds.
%   Needs inner.abstract to be outer.concrete (same class, name, state, input, initial and
%   output sets, time domain, disturbance and measurement noise, and the same dynamics: equal
%   matrices of a linear_system, otherwise every other field equal, functions as handles, so
%   use one record for both steps). The relation
%   comes from the composition rule of the kind (alternating simulation: Tabuada 2009,
%   Prop. 4.23, one common output set); otherwise the chain is refused (or kept without
%   relation with 'strict', false). Python ddma.core.compose.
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
different = different_dynamics(ia, oc);
if ~isempty(different)
    error('ddma:compose', ['compose needs inner.abstract to be outer.concrete, but the middle ' ...
        'systems of the two steps differ in: %s (functions are compared as handles: use one ' ...
        'record for both steps)'], strjoin(different, ', '));
end
strict = true;
for k = 1:2:numel(varargin)
    if strcmp(varargin{k}, 'strict'), strict = logical(varargin{k + 1});
    else, error('ddma:compose', 'unknown option ''%s''', varargin{k}); end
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
    if strict
        error('ddma:compose:unsupported', ['compose refuses to chain these steps: MATLAB ' ...
            'implements only the alternating-simulation rule (Python also composes simulation, ' ...
            'feedback refinement and behaviour inclusion steps and records chained guarantees; ' ...
            'docs/getting-started/chaining.md); ' ...
            'pass ''strict'', false to keep the steps without a claim for the chain']);
    end
    a = ddma.abstraction_record(inner.concrete, outer.abstract, [], deps, m, {inner, outer});
    return
end
k = ddma.relation_kind(r.kind);
srcs = k.compose.sources;
if ~r.precision.exact && strcmp(r.kind, 'alternating_simulation')
    srcs = [srcs(:)', {ddma.citation('tabuada2009verification', 'Prop. 4.23 with the triangle inequality [elementary]; cf. Sec. 9.1 (precisions add for approximate (bi)simulation)')}];
end
g = ddma.guarantee(ddma.claim('relation_holds', 'relation', r.kind, 'left', r.left), ...
    'sources', srcs, 'depends_on', deps, ...
    'note', 'composition of the relations of the two steps', 'results', k.compose.results);
a = ddma.abstraction_record(inner.concrete, outer.abstract, r, {g}, m, {inner, outer});
end

function r = compose_alternating(inner, outer)
r = [];
r1 = inner.relation; r2 = outer.relation;
if ~strcmp(r1.left, 'abstract') || ~strcmp(r2.left, 'abstract'), return, end
Y = inner.concrete.output_space;
ss = @ddma.internal.same_set;
if ~(ss(Y, inner.abstract.output_space) && ss(Y, outer.concrete.output_space) && ...
        ss(Y, outer.abstract.output_space)), return, end
[om, op] = composed_precision(r1, r2);
if isempty(om), return, end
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
r = ddma.relation(r1.kind, 'abstract', 'output_match', om, ...
    'precision', op, 'witness', w, 'interface', f, 'two_sided', false);
end

function [om, op] = composed_precision(r1, r2)
% Exact relations with 'equal' stay exact (Tabuada 2009, Prop. 4.23); two 'distance'
% relations in one distance with the triangle inequality and scalar precisions compose with
% the sum of the precisions (Prop. 4.23 for conditions 1 and 3, the triangle inequality for
% condition 2 [elementary]; cf. Sec. 9.1). Python _composed_precision.
om = []; op = [];
p1 = r1.precision; p2 = r2.precision;
if p1.delta ~= 0 || p2.delta ~= 0, return, end
n1 = r1.output_match.name; n2 = r2.output_match.name;
if strcmp(n1, 'equal') && strcmp(n2, 'equal') && p1.exact && p2.exact
    om = ddma.output_match('equal'); op = ddma.precision(); return
end
if ~(strcmp(n1, 'distance') && strcmp(n2, 'distance')), return, end
d1 = rmfield(r1.output_match.metric, 'distance'); d2 = rmfield(r2.output_match.metric, 'distance');
if ~isequal(d1, d2) || ~d1.triangle, return, end
e1 = p1.epsilon; e2 = p2.epsilon;
if isstruct(e1) || isstruct(e2) || ~isscalar(e1) || ~isscalar(e2), return, end
om = ddma.output_match('distance', r1.output_match.metric); op = ddma.precision(e1 + e2);
end

function out = different_dynamics(a, b)
% The fields beyond the signature in which two records of one class differ. Labels do not
% count, nor handles that are built from other fields. Two handles are equal only as copies of
% one handle. Python _differences.
known = {'type', 'class', 'name', 'state_space', 'input_space', 'output_space', 'initial', ...
         'time', 'disturbance', 'measurement_noise', 'output_name', ...
         'state_names', 'input_names', 'disturbance_names'};
if strcmp(a.class, 'LinearSystem')  % its handles are built from the matrices
    known = [known, {'step', 'rhs', 'dynamics', 'vector_field', 'known_part', 'successor_box'}];
    if any(strcmp(a.output_name, {'linear_output', 'linear_output_with_feedthrough'}))
        known = [known, {'output'}];
    end
end
if isfield(a, 'dynamics') && isfield(b, 'dynamics'), known = [known, {'step'}]; end
if isfield(a, 'vector_field') && isfield(b, 'vector_field'), known = [known, {'rhs'}]; end
if strcmp(a.output_name, 'identity_output'), known = [known, {'output'}]; end
out = {};
names = setdiff(union(fieldnames(a), fieldnames(b)), known);
for f = names(:)'
    if ~isfield(a, f{1}) || ~isfield(b, f{1}) || ~isequal(a.(f{1}), b.(f{1}))
        out{end + 1} = f{1}; %#ok<AGROW>
    end
end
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
