function n = noise_view(system, data_law)
%NOISE_VIEW The noise struct of a benchmark entry, read from its system (roadmap M1.5).
%   n = ddma.benchmarks.noise_view(b.system, data_law): fields process (the disturbance
%   support, or []), measurement (the measurement-noise support, or []), distribution,
%   data_law (how the source drew w for its data; '' when it does not say) and kind
%   ('none', 'bounded' or 'stochastic'). Python: the read-only view Benchmark.noise.
if nargin < 2, data_law = ''; end
process = []; dist = []; meas = [];
if ~isempty(system.disturbance)
    process = system.disturbance.support; dist = system.disturbance.distribution;
end
if isfield(system, 'measurement_noise') && ~isempty(system.measurement_noise)
    meas = system.measurement_noise.support;
end
kind = 'none';
if ~isempty(process) || ~isempty(meas), kind = 'bounded'; end
if ~isempty(dist), kind = 'stochastic'; end
n = struct('process', process, 'measurement', meas, 'distribution', dist, ...
    'data_law', data_law, 'kind', kind);
end
