function xs = simulate(b, x0, U, W)
%SIMULATE Trajectory of a discrete-time benchmark, (N+1) x n_x; row k+1 is x_k.
%   xs = ddma.benchmarks.simulate(b, x0, U)      % U is N x n_u, no disturbance
%   xs = ddma.benchmarks.simulate(b, x0, U, W)   % W is N x n_w
s = b.system;
if ~strcmp(s.time.type, 'discrete_time'), error('ddma:benchmarks:simulate', 'discrete-time systems only'); end
N = size(U, 1);
if nargin < 4 || isempty(W), W = zeros(N, s.n_w); end
xs = zeros(N + 1, s.n_x);
xs(1, :) = x0(:)';
for k = 1:N
    xs(k + 1, :) = s.step(xs(k, :), U(k, :), W(k, :));
end
end
