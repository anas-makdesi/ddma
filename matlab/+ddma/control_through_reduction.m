function res = control_through_reduction(T, X0, U, W, safe_output, steps, varargin)
%CONTROL_THROUGH_REDUCTION Finite-horizon output safety through a reduced model (R-0036).
%   res = ddma.control_through_reduction(T, X0, U, W, safe_output, steps, 'order', r,
%   'cells', [k ...], 'inputs', P, 'u_ref', [], 'w_ref', [], 'grid_margin', 0.05) for a
%   discrete-time ddma.linear_system plant T: reduce by ddma.balanced_reduction (reference:
%   the centres of U and W by default), compute ddma.reduced_error_range, grid the reduced
%   model on the box hull of its states reachable in steps steps from the paired X0
%   (ddma.state_range, enlarged by grid_margin of its width per side), shrink the safe
%   output box step by step (ddma.output_masks), run ddma.safety_horizon and refine with the
%   reduced model as controller memory: the plant is read once and never measured again
%   (R-0036, Theorems 1-2, new, reviewed; elementary: the no-measurement, discrete-time case
%   of Girard and Pappas 2009). cells: cells per reduced axis; inputs: the input points
%   (p x m), all in U.
%   res: struct with controller, abstraction, grid_box, model, error ({lo, hi}), guarantee,
%   info, and handle certified(x0). The controller has the methods of ddma.refine:
%     tf = ctrl.certified(x0)    one logical per row of x0 (paired state in a winning cell
%                                at step 0, R-0036 Corollary 3);
%     m = ctrl.start(x0)         memory struct (xr, k), or [] when x0 is not certified;
%     [u, p] = ctrl.choose(x, m, pick, rs)   x ignored; pick 'center' (first allowed point)
%                                or 'random' (drawn with the RandStream rs, default the
%                                global generator; Python's rng); [] after the horizon or
%                                outside the domain;
%     m = ctrl.update(m, p, x)   the reduced model's successor under input point p (1-based)
%                                and the next step; the plant is not read.
%   Python ddma.reduced_control.control_through_reduction.
o = ddma.internal.name_values(struct('order', [], 'cells', [], 'inputs', [], 'u_ref', [], ...
    'w_ref', [], 'grid_margin', 0.05), varargin);
ddma.internal.rc_check_plant(T);
[n, mu] = size(T.B); %#ok<ASGLU>
[ul, uh] = ddma.internal.rc_box(U, mu, 'U');
inputs = double(o.inputs);
if size(inputs, 2) ~= mu || any(any(bsxfun(@lt, inputs, ul) | bsxfun(@gt, inputs, uh)))
    error('ddma:reduced_control', 'the input points must lie in U');
end
u_ref = o.u_ref; if isempty(u_ref), u_ref = 0.5 * (ul + uh); end
w_ref = o.w_ref;
if size(T.E, 2)
    if isempty(W), error('ddma:reduced_control', 'the plant has a disturbance: give the box W'); end
    [wl, wh] = ddma.internal.rc_box(W, size(T.E, 2), 'W');
    if isempty(w_ref), w_ref = 0.5 * (wl + wh); end
end
model = ddma.balanced_reduction(T, o.order, u_ref, w_ref);
[elo, ehi] = ddma.reduced_error_range(model, X0, U, W, steps);
s = model.system;
[rlo, rhi] = ddma.state_range(s.A, s.B, s.c, X0, U, steps, 'M', model.M, 'm', model.m);
Xr = ddma.internal.rc_grid_box(rlo, rhi, o.grid_margin);
A = ddma.build_reduced_abstraction(model, Xr, o.cells, inputs);
masks = ddma.output_masks(A, s.C, model.y_offset, safe_output, elo, ehi);
H = ddma.safety_horizon(A, masks);
err = ddma.guarantee(ddma.claim('error_bound', 'metric', ['y_k - y_hat_k in [lo(k), ' ...
    'hi(k)] for k <= horizon, every disturbance in W'], 'value', max(max(max(-elo, ehi)))), ...
    'sources', {ddma.citation('leguernic2010reachability', 'Props. 1-2 (form of eq. (9))')}, ...
    'results', {'R-0036'}, 'note', ['exact per-step error range with the disturbance ' ...
    'acting on the plant only (R-0036, Proposition 4), widened by a rounding margin']);
g = ddma.guarantee(ddma.claim('specification_satisfied', 'specification', ...
    'output_safety_control'), 'sources', {ddma.citation('reissig2017feedback', ...
    'Def. V.2, Thm. VI.3')}, 'results', {'R-0036'}, 'depends_on', {err, A.guarantee}, ...
    'note', ['reduced model as controller memory (plant read once, never measured again), ' ...
    'specification shrunk by the per-step error range, finite-horizon safety on a grid of ' ...
    'the reduced model (R-0036, Theorems 1-2; elementary: the no-measurement, discrete-time ' ...
    'case of the Girard-Pappas 2009 scheme, which measures the plant through an interface)']);
ctrl = ddma.internal.rc_controller(H, inputs, g, model);
res = struct('type', 'reduced_control_result', 'controller', ctrl, 'abstraction', A, ...
    'grid_box', Xr, 'model', model, 'error', {{elo, ehi}}, 'guarantee', g, ...
    'info', struct('order', o.order, 'hsv', model.truncation.hsv, 'cells', o.cells));
res.certified = ctrl.certified;
end
