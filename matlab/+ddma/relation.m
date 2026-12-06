function r = relation(kind, left, varargin)
%RELATION Which relation holds, in which direction, and how it is represented (M1.1).
%   r = ddma.relation(kind, left, 'output_match', m, 'precision', p, 'witness', w,
%   'interface', f, 'two_sided', false). kind is a registered key (ddma.relation_kind);
%   left is 'concrete' or 'abstract', the system written on the left of the symbol.
%   Pairs are always (concrete, abstract). Python ddma.core.Relation.
ddma.relation_kind(kind);
if ~any(strcmp(left, {'concrete', 'abstract'}))
    error('ddma:relation', 'left must be ''concrete'' or ''abstract''');
end
d = struct('output_match', [], 'precision', ddma.precision(), 'witness', [], ...
           'interface', [], 'two_sided', false);
o = ddma.internal.name_values(d, varargin);
r = struct('type', 'relation', 'kind', kind, 'left', left, 'output_match', o.output_match, ...
           'precision', o.precision, 'witness', o.witness, 'interface', o.interface, ...
           'two_sided', logical(o.two_sided));
end
