function [ylo, yhi, ok, msg] = ddma_cora_box_images(name, fun_str, n, m, lo, hi, ulo, uhi, tau, opts)
% ddma_cora_box_images - CORA bridge of ddma.reach_tools.CORAOracle.
%
% For each row k, CORA's reach (nonlinearSys) from the box [lo(k,:), hi(k,:)] with the
% time-varying uncertain input u(t) in [ulo(k,:), uhi(k,:)] (ddma's input point and
% disturbance box stacked) over [0, tau]; the answer is the interval hull of the time-point
% set at tau. A row CORA cannot finish gets ok(k) = false (ddma then claims nothing for it).
%
%   name     - system name (CORA caches derivative files under it)
%   fun_str  - '@(x,u) [...]' dynamics
%   n, m     - number of states and of (stacked) inputs
%   opts     - CORA options struct (e.g. alg = 'lin-adaptive'); the extra field R0_type =
%              'polyZonotope' turns the initial box into a polynomial zonotope

persistent systems
if isempty(systems)
    systems = containers.Map();
end
if ~isKey(systems, name)
    systems(name) = nonlinearSys(name, str2func(fun_str), n, m);
end
sys = systems(name);

R0_type = 'zonotope';
if isfield(opts, 'R0_type')
    R0_type = opts.R0_type;
    opts = rmfield(opts, 'R0_type');
end

K = size(lo, 1);
ylo = zeros(K, n); yhi = zeros(K, n); ok = true(K, 1); msg = '';
for k = 1:K
    try
        params = struct();
        params.tFinal = tau;
        R0 = zonotope(interval(lo(k,:)', hi(k,:)'));
        if strcmp(R0_type, 'polyZonotope')
            R0 = polyZonotope(R0);
        end
        params.R0 = R0;
        params.U = zonotope(interval(ulo(k,:)', uhi(k,:)'));
        R = reach(sys, params, opts);
        % CORA may split the set (finite maxError): hull of the time-point sets at tau of
        % every branch that reaches tau; branches ending earlier have children
        lo_k = inf(1, n); hi_k = -inf(1, n); found = false;
        for b = 1:numel(R)
            t_end = R(b).timePoint.time{end};
            if abs(t_end - tau) <= 1e-9 * max(1, tau)
                I = interval(R(b).timePoint.set{end});
                lo_k = min(lo_k, infimum(I)'); hi_k = max(hi_k, supremum(I)');
                found = true;
            end
        end
        if ~found
            error('ddma:cora', 'no branch of the reachable set reaches %g', tau);
        end
        ylo(k,:) = lo_k;
        yhi(k,:) = hi_k;
        if any(~isfinite(ylo(k,:))) || any(~isfinite(yhi(k,:)))
            error('ddma:cora', 'non-finite box');
        end
    catch err
        ok(k) = false;
        ylo(k,:) = 0; yhi(k,:) = 0;
        if isempty(msg)
            msg = err.message;
        end
    end
end
end
