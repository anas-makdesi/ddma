function p = precision(epsilon, delta)
%PRECISION Precision (epsilon, delta) of a relation (roadmap M1.1); Python ddma.core.Precision.
%   epsilon: scalar or vector (componentwise), >= 0, a ddma.deviation_range (the output
%   deviation lies in a box) or a ddma.per_step value; delta: probability error of a
%   stochastic relation, in [0, 1]. Both 0 (the default) is an exact relation. The field
%   exact tells whether epsilon means equal outputs (at every step) and delta is 0.
if nargin < 1, epsilon = 0; end
if nargin < 2, delta = 0; end
if ~isstruct(epsilon) && (any(epsilon(:) < 0) || any(~isfinite(epsilon(:))))
    error('ddma:precision', 'epsilon must be finite and non-negative');
end
if ~(delta >= 0 && delta <= 1), error('ddma:precision', 'delta must lie in [0, 1]'); end
if ~isstruct(epsilon), epsilon = double(epsilon); end
p = struct('type', 'precision', 'epsilon', epsilon, 'delta', double(delta));
p.exact = value_exact(epsilon) && p.delta == 0;
end

function tf = value_exact(e)
if isstruct(e) && strcmp(e.type, 'per_step')
    tf = all(cellfun(@value_exact, e.values));
elseif isstruct(e)
    tf = all(e.lo == 0) && all(e.hi == 0);
else
    tf = all(e(:) == 0);
end
end
