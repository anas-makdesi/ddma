function [map, tau, integration] = ir_flow(fl, tau, integration)
%IR_FLOW The map, period and integration settings of a flow (internal, interval reachability).
%   fl: a struct of ddma.ode_flow (or any struct with a handle map and optional tau, exact,
%   integration) or a handle flow(x, u, w). integration: [] when the flow says it is exact
%   (field exact = true), else the given settings, the flow's, or "caller's flow" (Python
%   _flow_integration).
if nargin < 2, tau = []; end
if nargin < 3, integration = []; end
exact = false; own = [];
if isstruct(fl)
    map = fl.map;
    if isempty(tau) && isfield(fl, 'tau'), tau = fl.tau; end
    if isfield(fl, 'exact'), exact = logical(fl.exact); end
    if isfield(fl, 'integration'), own = fl.integration; end
else
    map = fl;
end
if exact
    integration = [];
elseif isempty(integration)
    integration = own;
    if isempty(integration), integration = struct('solver', 'caller''s flow'); end
end
end
