function W = uncertainty(varargin)
%UNCERTAINTY What is known about a disturbance or a measurement noise (roadmap M1.1).
%   W = ddma.uncertainty('support', S, 'distribution', d): a set (e.g. ddma.box(w_lo, w_hi))
%   containing every value, a law (any value; [] when absent), or both. Python
%   ddma.core.Uncertainty.
o = ddma.internal.name_values(struct('support', [], 'distribution', []), varargin);
W = struct('type', 'uncertainty', 'support', o.support, 'distribution', o.distribution);
end
