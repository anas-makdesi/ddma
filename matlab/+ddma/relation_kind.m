function k = relation_kind(key)
%RELATION_KIND The registered relation kind 'key' (roadmap M1.1).
%   Fields as in relation_kinds.json and the Python RelationKind: key, symbol, usual_left,
%   transfers (per value of left: cell of 'control', 'verification', 'negative'), start,
%   output_condition, needs_interface, compose (rule, its sources and theory-register
%   results, or []), sources, results (theory-register IDs of the transfer results).
%   ddma.relation_kind() returns the struct of all kinds.
if nargin < 1, k = ddma.internal.kind_registry('all'); return, end
k = ddma.internal.kind_registry('get', key);
end
