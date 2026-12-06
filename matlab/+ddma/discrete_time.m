function T = discrete_time(tau)
%DISCRETE_TIME Discrete time domain (roadmap M1.1); tau = sampling period or [] (default).
%   Same as the Python ddma.core.DiscreteTime(period=tau).
if nargin < 1, tau = []; end
T = struct('type', 'discrete_time', 'period', tau);
end
