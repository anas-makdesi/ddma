function n = make_noise(process, data_law)
%MAKE_NOISE Noise struct: process set W (box struct or []), kind 'none' or 'bounded'.
%   Mirrors Python's ddma.benchmarks.Noise (measurement noise and stochastic laws: planned).
if nargin < 1, process = []; end
if nargin < 2, data_law = ''; end
kind = 'none';
if ~isempty(process), kind = 'bounded'; end
n = struct('process', process, 'measurement', [], 'distribution', [], 'data_law', data_law, ...
    'kind', kind);
end
