function flow = ode_flow(f, tau, varargin)
%ODE_FLOW The flow over tau of dx/dt = f(x, u, w) with u and w held constant.
%   flow = ddma.ode_flow(f, tau, 'rtol', 1e-9, 'atol', 1e-11): a struct whose handle
%   flow.map(x, u, w) gives the states at tau (k x n) from the rows x (k x n), u (k x m or
%   one row), w (k x n_w or one row), integrating all rows as one system with ode45
%   (Dormand-Prince, the method of SciPy's RK45 that Python uses; results agree to the
%   tolerances, not bit for bit). Fields tau, integration (solver, rtol, atol) and exact =
%   false: the integration error is not bounded (as in TIRA, Meyer et al. 2019 Sec. 2), so
%   oracles built on it carry an uncertified integration assumption. Pass flow (the struct)
%   or flow.map where a flow is expected. Same as the Python
%   ddma.interval_reachability.ode_flow.
o = ddma.internal.name_values(struct('rtol', 1e-9, 'atol', 1e-11), varargin);
tau = double(tau);
if ~(tau > 0), error('ddma:ode_flow', 'tau must be positive'); end
flow = struct('type', 'flow', 'tau', tau, 'exact', false, ...
    'integration', struct('solver', 'ode45', 'rtol', o.rtol, 'atol', o.atol));
flow.map = @(varargin) integrate(f, tau, o, varargin{:});
end

function y = integrate(f, tau, o, x, u, w)
[k, n] = size(x);
if nargin < 5 || isempty(u), u = zeros(k, 0); end
if nargin < 6 || isempty(w), w = zeros(k, 0); end
if size(u, 1) == 1 && k > 1, u = repmat(u, k, 1); end
if size(w, 1) == 1 && k > 1, w = repmat(w, k, 1); end
rhs = @(t, z) reshape(f(reshape(z, k, n), u, w), [], 1);
opts = odeset('RelTol', o.rtol, 'AbsTol', o.atol);
[~, Z] = ode45(rhs, [0, tau], x(:), opts);
y = reshape(Z(end, :), k, n);
end
