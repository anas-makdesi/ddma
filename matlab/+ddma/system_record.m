function T = system_record(varargin)
%SYSTEM_RECORD The core System signature as a struct (roadmap M1.1).
%   T = ddma.system_record('state_space', X, 'input_space', U, ...) with optional 'output_space'
%   (default X), 'output' (handle H, default identity), 'initial' (default X), 'time'
%   (default ddma.discrete_time()), 'disturbance', 'measurement_noise' (ddma.uncertainty
%   or []), 'name' and 'class' (default 'UnknownSystem': no dynamics capability). A
%   capability is a handle field added to the struct (e.g. successor_bounds), so
%   isfield(T, 'successor_bounds') plays the role of the Python isinstance check.
%   Python: ddma.core.UnknownSystem and its siblings.
d = struct('state_space', [], 'input_space', [], 'output_space', [], 'output', [], ...
           'initial', [], 'time', ddma.discrete_time(), 'disturbance', [], ...
           'measurement_noise', [], 'name', '', 'class', 'UnknownSystem');
o = ddma.internal.name_values(d, varargin);
if isempty(o.output_space), o.output_space = o.state_space; end
if isempty(o.initial), o.initial = o.state_space; end
if isempty(o.output), o.output = @(x) x; o.output_name = 'identity_output';
else, o.output_name = func2str(o.output); end
T = struct('type', 'system', 'class', o.class, 'name', o.name, ...
           'state_space', o.state_space, 'input_space', o.input_space, ...
           'output_space', o.output_space, 'initial', o.initial, 'time', o.time, ...
           'disturbance', o.disturbance, 'measurement_noise', o.measurement_noise);
T.output = o.output;
T.output_name = o.output_name;
end
