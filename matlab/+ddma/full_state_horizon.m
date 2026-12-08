function res = full_state_horizon(T, X0, U, W, safe_output, steps, varargin)
%FULL_STATE_HORIZON Finite-horizon output safety on a grid of the full plant with state feedback.
%   res = ddma.full_state_horizon(T, X0, U, W, safe_output, steps, 'cells', [k ...],
%   'inputs', P, 'grid_margin', 0.05): box images of A x + B u + c + E W from the
%   bounded-derivative cones with the exact Jacobian (thesis Sec. 3.1.2; the disturbance as
%   an additive box), a grid on the box hull of the states reachable in steps steps from X0
%   (ddma.state_range, enlarged by grid_margin), ddma.safety_horizon and a controller that
%   measures the plant state at every step (feedback refinement, Reissig et al. 2017,
%   Thm. VI.3); memory is the step k. res as ddma.control_through_reduction (model [],
%   error zeros). Python ddma.reduced_control.full_state_horizon.
o = ddma.internal.name_values(struct('cells', [], 'inputs', [], 'grid_margin', 0.05), varargin);
ddma.internal.rc_check_plant(T);
[n, mu] = size(T.B);
[ul, uh] = ddma.internal.rc_box(U, mu, 'U');
inputs = double(o.inputs);
if size(inputs, 2) ~= mu || any(any(bsxfun(@lt, inputs, ul) | bsxfun(@gt, inputs, uh)))
    error('ddma:reduced_control', 'the input points must lie in U');
end
E = T.E;
if size(E, 2)
    if isempty(W), error('ddma:reduced_control', 'the plant has a disturbance: give the box W'); end
    [wl, wh] = ddma.internal.rc_box(W, size(E, 2), 'W');
    wc = 0.5 * (wl + wh)'; wr = 0.5 * (wh - wl)';
    c = T.c(:) + E * wc;
    wrad = (abs(E) * wr)';
    [lo, hi] = ddma.state_range(T.A, T.B, T.c, X0, U, steps, 'E', E, 'W', W);
else
    c = T.c(:); wrad = zeros(1, n);
    [lo, hi] = ddma.state_range(T.A, T.B, T.c, X0, U, steps);
end
Xg = ddma.internal.rc_grid_box(lo, hi, o.grid_margin);
edges = ddma.uniform_partition(Xg.lo, Xg.hi, o.cells);
A = ddma.internal.rc_linear_abstraction(T.A, T.B, c, -wrad, wrad, edges, inputs, ...
    'exact Jacobian of the linear plant');
masks = ddma.output_masks(A, T.C, zeros(1, size(T.C, 1)), safe_output, [], [], steps);
H = ddma.safety_horizon(A, masks);
g = ddma.guarantee(ddma.claim('specification_satisfied', 'specification', ...
    'output_safety_control'), 'sources', {ddma.citation('reissig2017feedback', ...
    'Def. V.2, Thm. VI.3')}, 'depends_on', {A.guarantee}, 'note', ['finite-horizon ' ...
    'safety on a grid of the full plant, state measured at every step (feedback ' ...
    'refinement; backward recursion, R-0036 Theorem 2 with the identity model [elementary])']);
ctrl = ddma.internal.rc_controller(H, inputs, g, []);
z = zeros(double(steps) + 1, size(T.C, 1));
res = struct('type', 'reduced_control_result', 'controller', ctrl, 'abstraction', A, ...
    'grid_box', Xg, 'model', [], 'error', {{z, z}}, 'guarantee', g, ...
    'info', struct('cells', o.cells));
res.certified = ctrl.certified;
end
