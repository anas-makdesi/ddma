function p = precision(epsilon, delta)
%PRECISION Precision (epsilon, delta) of a relation (roadmap M1.1); Python ddma.core.Precision.
%   epsilon: scalar or vector (componentwise), >= 0; delta: probability error of a
%   stochastic relation, in [0, 1]. Both 0 (the default) is an exact relation.
if nargin < 1, epsilon = 0; end
if nargin < 2, delta = 0; end
if any(epsilon(:) < 0) || any(~isfinite(epsilon(:)))
    error('ddma:precision', 'epsilon must be finite and non-negative');
end
if ~(delta >= 0 && delta <= 1), error('ddma:precision', 'delta must lie in [0, 1]'); end
p = struct('type', 'precision', 'epsilon', double(epsilon), 'delta', double(delta));
end
