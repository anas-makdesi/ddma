function check_relation(concrete, abstract, r)
%CHECK_RELATION Side conditions of the relation's kind (internal; Python RelationKind.check).
k = ddma.relation_kind(r.kind);
if ~any(strcmp(r.kind, {'simulation', 'alternating_simulation'}))
    error('ddma:relation', ['the side conditions of ''%s'' are not implemented yet; a ' ...
          'relation of this kind cannot be checked, so it is not built'], r.kind);
end
if k.output_condition && isempty(r.output_match)
    error('ddma:relation', '%s has an output condition: give an output_match', r.kind);
end
if k.needs_interface && isempty(r.interface)
    error('ddma:relation', '%s refines controllers through an interface: give one', r.kind);
end
if r.precision.delta ~= 0 && ~k.stochastic
    error('ddma:relation', 'delta ~= 0 is only meaningful for a stochastic relation');
end
if strcmp(r.output_match.name, 'equal') && any(r.precision.epsilon(:) ~= 0)
    error('ddma:relation', 'output match ''equal'' needs epsilon = 0');
end
if ~ddma.internal.same_set(concrete.output_space, abstract.output_space)
    error('ddma:relation', '%s compares outputs in one common output set', r.kind);
end
end
