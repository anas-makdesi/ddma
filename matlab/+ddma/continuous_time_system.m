function T = continuous_time_system(f, X, U, varargin)
%CONTINUOUS_TIME_SYSTEM dx/dt = f(x, u, w) known from a model (roadmap M1.5).
%   T = ddma.continuous_time_system(f, X, U, ...): as ddma.discrete_time_system with a
%   vector field f in place of the step (time ddma.continuous_time(), no 'known_part') and
%   the capability handle rhs(x, u[, w]). ddma.sample_system(T, tau) gives a
%   discrete-time system for simulation and data. Python: ddma.core.ContinuousTimeSystem.
d = struct('disturbance', [], 'n_w', [], 'output_space', [], 'output', [], ...
           'initial', [], 'time', ddma.continuous_time(), 'measurement_noise', [], 'name', '', ...
           'state_names', {{}}, 'input_names', {{}}, 'disturbance_names', {{}});
o = ddma.internal.name_values(d, varargin);
if ~isa(f, 'function_handle'), error('ddma:system', 'vector_field must be a function handle'); end
if ~strcmp(o.time.type, 'continuous_time')
    error('ddma:system', 'a continuous-time system has a continuous_time time domain');
end
T = ddma.internal.statespace_record('ContinuousTimeSystem', X, U, o);
T.vector_field = f;
T.rhs = @(x, u, varargin) ddma.internal.point_eval(f, T, x, u, varargin{:});
end
