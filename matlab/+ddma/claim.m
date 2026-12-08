function c = claim(kind, varargin)
%CLAIM What a guarantee asserts (roadmap M1.1): ddma.claim(kind, field, value, ...).
%   Kinds as in Python: 'model_containment', 'relation_holds' (fields relation, left),
%   'specification_satisfied' (specification; every safety result), 'controlled_invariance'
%   (kept for old records),
%   'closed_loop_simulated' (ddma.refine), 'reach_set_inclusion' (horizon),
%   'value_bounds', 'error_bound', 'pair_inequality' (inequality, violation, parameters;
%   bounds estimated from data hold for a fresh pair). The set is open.
c = struct('type', 'claim', 'kind', kind);
for k = 1:2:numel(varargin), c.(varargin{k}) = varargin{k + 1}; end
end
