function D = sample_transitions(T, n, varargin)
%SAMPLE_TRANSITIONS n transitions of a system with point dynamics (roadmap M1.5).
%   D = ddma.sample_transitions(T, n) for T from ddma.discrete_time_system or a
%   discrete-time ddma.linear_system: states drawn from T.state_space, inputs from
%   T.input_space (options 'states', 'inputs' give other sets with a sample handle), then
%   the disturbance from its law when the uncertainty holds one with a sample(n) handle,
%   else uniformly on its support (a choice of ddma; a worst-case guarantee does not
%   depend on it). Returns a ddma.transition_data struct. Errors when T has measurement
%   noise (noisy outputs arrive with roadmap M4.1). Uses MATLAB's rand stream: the
%   numbers differ from Python's for the same seed. Python: T.sample_transitions(rng, n).
o = ddma.internal.name_values(struct('states', [], 'inputs', []), varargin);
if ~isfield(T, 'step'), error('ddma:sample_transitions', 'T has no point dynamics (step)'); end
if ~isempty(T.measurement_noise)
    error('ddma:sample_transitions', 'noisy outputs are not measured yet (roadmap M4.1)');
end
Sx = o.states; if isempty(Sx), Sx = T.state_space; end
Su = o.inputs; if isempty(Su), Su = T.input_space; end
X = Sx.sample(n); U = Su.sample(n);
if T.n_w == 0
    W = zeros(n, 0);
elseif isempty(T.disturbance)
    error('ddma:sample_transitions', 'the system has a disturbance input but no set or law');
elseif isstruct(T.disturbance.distribution) && isfield(T.disturbance.distribution, 'sample')
    W = T.disturbance.distribution.sample(n);
else
    W = T.disturbance.support.sample(n);
end
D = ddma.transition_data(X, U, T.step(X, U, W));
end
