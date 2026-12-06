function T = discrete_time_system(f, X, U, varargin)
%DISCRETE_TIME_SYSTEM x+ = f(x, u, w) known from a model (roadmap M1.5).
%   T = ddma.discrete_time_system(f, X, U, ...) with f a handle on rows (x: k x n_x,
%   u: k x n_u, w: k x n_w; returns k x n_x) and X, U sets with a dimension (ddma.box).
%   Name-value options: 'disturbance' (ddma.uncertainty or a set, taken as its support),
%   'n_w' (default: the support's dim), 'known_part' (handle g(x, u), when the source splits
%   the dynamics as f + g; f stays the whole right-hand side), 'output_space', 'output',
%   'initial', 'time' (default ddma.discrete_time()), 'measurement_noise', 'name',
%   'state_names', 'input_names', 'disturbance_names' (labels, cell arrays of char).
%   The struct is a ddma.system_record (class 'DiscreteTimeSystem') with n_x, n_u, n_w and the
%   capability handle step(x, u[, w]) (w = 0 when omitted; one row of u or w is used for
%   every row of x). Data: ddma.sample_transitions(T, n). No set-valued successors: a sound
%   successor set of a nonlinear model needs a method of its own.
%   Python: ddma.core.DiscreteTimeSystem.
d = struct('disturbance', [], 'n_w', [], 'known_part', [], 'output_space', [], ...
           'output', [], 'initial', [], 'time', ddma.discrete_time(), ...
           'measurement_noise', [], 'name', '', ...
           'state_names', {{}}, 'input_names', {{}}, 'disturbance_names', {{}});
o = ddma.internal.name_values(d, varargin);
if ~isa(f, 'function_handle'), error('ddma:system', 'dynamics must be a function handle'); end
if ~strcmp(o.time.type, 'discrete_time')
    error('ddma:system', 'a discrete-time system has a discrete_time time domain');
end
T = ddma.internal.statespace_record('DiscreteTimeSystem', X, U, o);
T.dynamics = f;
T.known_part = o.known_part;
T.step = @(x, u, varargin) ddma.internal.point_eval(f, T, x, u, varargin{:});
end
