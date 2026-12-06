function s = make_system(dynamics, time, n_x, n_u, n_w, varargin)
%MAKE_SYSTEM Deprecated (roadmap M1.5): the core system struct of a benchmark-style call.
%   s = ddma.benchmarks.make_system(f, time, n_x, n_u, n_w, ...) with time 'discrete',
%   'continuous' or 'map' returns ddma.discrete_time_system (time ddma.discrete_time(tau)),
%   ddma.continuous_time_system or, for 'map' (n_x = 0), ddma.set_valued_map with
%   fun(z, w) = f([], z, w). Name/value pairs: n_r, tau (discrete time only; a continuous-time
%   source's period goes in the entry's setup), known_part, state_names, input_names,
%   disturbance_names, state_space, input_space (default: the whole space), disturbance.
%   Warns 'ddma:benchmarks:deprecated': build the core structs directly. Python:
%   ddma.benchmarks.System.
warning('ddma:benchmarks:deprecated', ['ddma.benchmarks.make_system is deprecated: use ' ...
    'ddma.discrete_time_system, ddma.continuous_time_system or ddma.set_valued_map']);
o = struct('n_r', [], 'tau', [], 'known_part', [], 'state_names', {{}}, 'input_names', {{}}, ...
    'disturbance_names', {{}}, 'state_space', [], 'input_space', [], 'disturbance', []);
o = ddma.internal.name_values(o, varargin);
whole = @(n) ddma.box(-inf(1, n), inf(1, n));
X = o.state_space; if isempty(X), X = whole(n_x); end
U = o.input_space; if isempty(U), U = whole(n_u); end
names = {'state_names', o.state_names, 'input_names', o.input_names, ...
    'disturbance_names', o.disturbance_names};
if ~isempty(o.tau) && ~strcmp(time, 'discrete')
    warning('ddma:benchmarks:tau', ['tau is not part of a %s record: put it in the ' ...
        'entry''s setup.tau'], time);
end
switch time
    case 'map'
        if ~isempty(o.known_part)
            error('ddma:benchmarks:make_system', 'known_part is for discrete time only');
        end
        if n_x ~= 0, error('ddma:benchmarks:make_system', 'a static map has no state (n_x = 0)'); end
        n_r = o.n_r; if isempty(n_r), n_r = 1; end
        s = ddma.set_valued_map(@(Z, W) dynamics(zeros(size(Z, 1), 0), Z, W), U, n_r, ...
            'disturbance', o.disturbance, 'n_w', n_w, 'input_names', o.input_names, ...
            'disturbance_names', o.disturbance_names);
    case 'discrete'
        s = ddma.discrete_time_system(dynamics, X, U, 'disturbance', o.disturbance, ...
            'n_w', n_w, 'known_part', o.known_part, 'time', ddma.discrete_time(o.tau), names{:});
    case 'continuous'
        if ~isempty(o.known_part)
            error('ddma:benchmarks:make_system', 'known_part is for discrete time only');
        end
        s = ddma.continuous_time_system(dynamics, X, U, 'disturbance', o.disturbance, ...
            'n_w', n_w, names{:});
    otherwise
        error('ddma:benchmarks:make_system', 'time must be discrete, continuous or map');
end
end
