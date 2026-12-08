function model = balanced_reduction(T, order, u_ref, w_ref)
%BALANCED_REDUCTION Reduced model of a plant by balanced truncation around a steady state.
%   model = ddma.balanced_reduction(T, order, u_ref, w_ref) for T a discrete-time
%   ddma.linear_system x+ = A x + B u + E w + c, y = C x: the deviation system (A, B, C)
%   (control input only) around the steady state x_s at u_ref, w_ref (ddma.steady_state) is
%   reduced by ddma.balanced_truncation (Tran et al. 2017, Sec. 3.1, square-root form); the
%   reduced model in the plant's input is xr+ = Ar xr + Br u - Br u_ref, yr = Cr xr + C x_s,
%   paired by xr(0) = W' (x(0) - x_s). The disturbance is left out (the controller does not
%   measure it); its whole effect goes into ddma.reduced_error_range (R-0036).
%   model: struct with plant, system (the reduced ddma.linear_system), M (r x n), m (1 x r)
%   (the pairing xr(0) = M x(0) + m), y_offset, order, method, truncation (the
%   ddma.balanced_truncation struct), reference (x_s, u_ref, w_ref), and handles pair(x0),
%   output(xr), step(xr, u) on rows. The reduced states' signs depend on the SVD (they can
%   differ from Python's); everything that does not depend on a basis (outputs, error
%   ranges, certified states) is the same. Python ddma.reduced_control.balanced_reduction.
if nargin < 4, w_ref = []; end
ddma.internal.rc_check_plant(T);
n = size(T.A, 1);
u_ref = double(u_ref(:)');
xs = ddma.steady_state(T, u_ref, w_ref);
free = ddma.box(-inf(1, n), inf(1, n));
dev = ddma.linear_system(T.A, T.B, free, T.input_space, 'C', T.C, 'time', T.time, ...
    'name', T.name);
bt = ddma.balanced_truncation(dev, order);
r = bt.reduced;
k = double(order);
nm = sprintf('(balanced truncation, k=%d)', k);
if ~isempty(T.name), nm = [T.name, ' ', nm]; end
red = ddma.linear_system(r.A, r.B, ddma.box(-inf(1, k), inf(1, k)), T.input_space, ...
    'c', -(r.B * u_ref(:)), 'C', r.C, 'time', T.time, 'name', nm);
M = bt.W';
m = -(bt.W' * xs(:))';
y_offset = (T.C * xs(:))';
model = struct('type', 'reduced_model', 'plant', T, 'system', red, 'M', M, 'm', m, ...
    'y_offset', y_offset, 'order', k, 'method', ...
    'balanced truncation in deviation coordinates (tran2017order Sec. 3.1)', ...
    'truncation', bt, 'reference', struct('x_s', xs, 'u_ref', u_ref, 'w_ref', w_ref));
model = ddma.internal.rc_model_handles(model);
end
