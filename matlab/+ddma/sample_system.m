function D = sample_system(T, tau, varargin)
%SAMPLE_SYSTEM Old name of ddma.discretize (M1 review D2); kept as an alias.
%   D = ddma.sample_system(T, tau, substeps, name) is ddma.discretize(T, tau, substeps, name).
D = ddma.discretize(T, tau, varargin{:});
end
