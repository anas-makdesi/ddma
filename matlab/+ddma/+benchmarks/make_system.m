function s = make_system(dynamics, time, n_x, n_u, n_w, varargin)
%MAKE_SYSTEM System struct of a benchmark entry (internal helper of the entry files).
%   Optional name/value pairs: n_r, tau, known_part, state_names, input_names,
%   disturbance_names. Mirrors Python's ddma.benchmarks.System.
%   Provisional: may change without a deprecation period until roadmap item M1.5.
s = struct('dynamics', dynamics, 'time', time, 'n_x', n_x, 'n_u', n_u, 'n_w', n_w, ...
    'n_r', n_x, 'tau', [], 'known_part', [], 'state_names', {{}}, 'input_names', {{}}, ...
    'disturbance_names', {{}});
for k = 1:2:numel(varargin)
    s.(varargin{k}) = varargin{k + 1};
end
end
