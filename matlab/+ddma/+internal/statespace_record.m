function T = statespace_record(cls, X, U, o)
%STATESPACE_RECORD The System signature of a state-space record with n_x, n_u, n_w (internal).
%   o holds disturbance (ddma.uncertainty, a set taken as its support, or []), n_w ([] reads
%   it from the support), output_space, output, initial, time, measurement_noise, name, and
%   optionally state_names, input_names, disturbance_names (labels; {} when absent).
dist = o.disturbance;
if ~isempty(dist) && ~(isstruct(dist) && isfield(dist, 'type') && strcmp(dist.type, 'uncertainty'))
    dist = ddma.uncertainty('support', dist);
end
noise = o.measurement_noise;
if ~isempty(noise) && ~(isstruct(noise) && isfield(noise, 'type') && strcmp(noise.type, 'uncertainty'))
    noise = ddma.uncertainty('support', noise);
end
n_w = o.n_w;
if isempty(n_w)
    if isempty(dist), n_w = 0;
    elseif isstruct(dist.support) && isfield(dist.support, 'dim'), n_w = dist.support.dim;
    else, error('ddma:system', 'give n_w: the disturbance support has no dimension');
    end
end
if ~isempty(dist) && isstruct(dist.support) && isfield(dist.support, 'dim') && ...
        dist.support.dim ~= n_w
    error('ddma:system', 'n_w is %d but the disturbance support has dim %d', n_w, ...
          dist.support.dim);
end
if ~(isstruct(X) && isfield(X, 'dim')) || ~(isstruct(U) && isfield(U, 'dim'))
    error('ddma:system', 'the state and input spaces need a dimension (e.g. ddma.box)');
end
args = {'state_space', X, 'input_space', U, 'output_space', o.output_space, ...
        'initial', o.initial, 'time', o.time, 'disturbance', dist, ...
        'measurement_noise', noise, 'name', o.name, 'class', cls};
if ~isempty(o.output), args = [args, {'output', o.output}]; end
T = ddma.system_record(args{:});
T.n_x = X.dim; T.n_u = U.dim; T.n_w = n_w;
names = {'state_names', 'input_names', 'disturbance_names'};
for k = 1:numel(names)
    T.(names{k}) = {};
    if isfield(o, names{k}), T.(names{k}) = o.(names{k}); end
end
end
