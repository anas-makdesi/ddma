function D = discretize(T, tau, substeps, name)
%DISCRETIZE Discrete-time system approximating the time-tau sampled system (roadmap M1.5).
%   D = ddma.discretize(T, tau, substeps) for a continuous-time system T (from
%   ddma.continuous_time_system or a continuous-time ddma.linear_system): a
%   ddma.discrete_time_system with time ddma.discrete_time(tau) whose step integrates the
%   vector field over [0, tau] with u and w held constant (constant signals are one kind of
%   label of the sampled system T_tau of Pola and Tabuada 2009, Def. 3.2), by substeps
%   (default 10) classical Runge-Kutta steps.
%   A numerical approximation for simulation and data, not an over-approximation: a sound
%   set-valued model of the sampled system needs a reachability bound. Holding the
%   disturbance constant over a period is a modelling choice of ddma (new).
%   Python: ContinuousTimeSystem.discretize(tau, substeps). Old name: ddma.sample_system.
if nargin < 3 || isempty(substeps), substeps = 10; end
if nargin < 4, name = T.name; end
if ~strcmp(T.time.type, 'continuous_time')
    error('ddma:discretize', 'discretize needs a continuous-time system');
end
if ~(tau > 0), error('ddma:discretize', 'the sampling period tau must be positive'); end
f = T.vector_field;
step = @(x, u, w) ddma.internal.rk4(f, x, u, w, tau, substeps);
args = {'disturbance', T.disturbance, 'n_w', T.n_w, 'output_space', T.output_space, ...
        'initial', T.initial, 'time', ddma.discrete_time(tau), ...
        'measurement_noise', T.measurement_noise, 'name', name};
labels = {'state_names', 'input_names', 'disturbance_names'};
for k = 1:numel(labels)  % structs built before the labels existed have none
    if isfield(T, labels{k}), args = [args, {labels{k}, T.(labels{k})}]; end
end
if ~strcmp(T.output_name, 'identity_output'), args = [args, {'output', T.output}]; end
D = ddma.discrete_time_system(step, T.state_space, T.input_space, args{:});
if isempty(T.output_space), D.output_space = []; end  % an unset Y stays unset
D.output_name = T.output_name;
end
