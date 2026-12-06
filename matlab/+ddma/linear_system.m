function T = linear_system(A, B, X, U, varargin)
%LINEAR_SYSTEM x+ = A x + B u + E w + c (or dx/dt = ...), y = C x + D u (roadmap M1.5).
%   T = ddma.linear_system(A, B, X, U, ...) with X, U sets with a dimension (ddma.box).
%   Name-value options: 'E' (default: no disturbance input), 'c' (default 0), 'C' (default
%   identity), 'D' (default 0), 'disturbance' (ddma.uncertainty or a set), 'n_w', 'time'
%   (ddma.discrete_time() default, or ddma.continuous_time()), 'output_space', 'initial',
%   'measurement_noise', 'name', 'state_names', 'input_names', 'disturbance_names'. With C = I and D = 0 (given or by default) the outputs are
%   the states (Y = X); otherwise output(x) = C x, or output(x, u) = C x + D u when D ~= 0
%   (then output(x) errors: H(x) is not defined), and output_space is [] unless given.
%   A disturbance set needs E.
%   Capabilities: step(x, u[, w]) in discrete time, rhs(x, u[, w]) in continuous time
%   (ddma.sample_system(T, tau) then gives a numerical discrete-time system); in discrete
%   time also successor_box(x_lo, x_hi, u_lo, u_hi): the smallest box containing
%   A x + B u + E w + c over the box of (x, u) and the box hull of the disturbance support,
%   per row (mid +- |A| rx + |B| ru + |E| rw; each coordinate is linear on a box, so its
%   range ends at vertices: elementary argument, no published source checked). So
%   ddma.abstraction(Xe, Ue, T) abstracts it through the model contract, as any learned
%   model. Data: ddma.sample_transitions(T, n). Python: ddma.core.LinearSystem
%   (LinearSystem.from_control converts python-control systems; Python only).
d = struct('E', [], 'c', [], 'C', [], 'D', [], 'disturbance', [], 'n_w', [], ...
           'time', ddma.discrete_time(), 'output_space', [], 'initial', [], ...
           'measurement_noise', [], 'name', '', ...
           'state_names', {{}}, 'input_names', {{}}, 'disturbance_names', {{}});
o = ddma.internal.name_values(d, varargin);
n = size(A, 1);
if size(A, 2) ~= n, error('ddma:linear_system', 'A must be square'); end
if isempty(B), B = zeros(n, 0); end
if size(B, 1) ~= n, error('ddma:linear_system', 'B must have %d rows', n); end
E = o.E; if isempty(E), E = zeros(n, 0); end
if size(E, 1) ~= n, error('ddma:linear_system', 'E must have %d rows', n); end
c = o.c; if isempty(c), c = zeros(1, n); end
c = c(:)';
C = o.C; if isempty(C), C = eye(n); end
if size(C, 2) ~= n, error('ddma:linear_system', 'C must have %d columns', n); end
D = o.D; if isempty(D), D = zeros(size(C, 1), size(B, 2)); end
if ~isequal(size(D), [size(C, 1), size(B, 2)])
    error('ddma:linear_system', 'D must be %d x %d', size(C, 1), size(B, 2));
end
identity_out = isequal(size(C), [n n]) && isequal(C, eye(n)) && ~any(D(:));
feed = any(D(:));
if ~isempty(o.disturbance) && size(E, 2) == 0
    error('ddma:linear_system', 'a disturbance is given but E has no columns: give E');
end
if isempty(o.n_w), o.n_w = size(E, 2); end
r = struct('disturbance', o.disturbance, 'n_w', o.n_w, 'output_space', o.output_space, ...
           'output', [], 'initial', o.initial, 'time', o.time, ...
           'measurement_noise', o.measurement_noise, 'name', o.name, ...
           'state_names', {o.state_names}, 'input_names', {o.input_names}, ...
           'disturbance_names', {o.disturbance_names});
if ~identity_out, r.output = @(x, varargin) linear_output(C, D, x, varargin{:}); end
T = ddma.internal.statespace_record('LinearSystem', X, U, r);
if ~identity_out
    T.output_name = 'linear_output';
    if feed, T.output_name = 'linear_output_with_feedthrough'; end
    if isempty(o.output_space), T.output_space = []; end
end
if T.n_x ~= n || T.n_u ~= size(B, 2) || T.n_w ~= size(E, 2)
    error('ddma:linear_system', 'the matrices and the sets give different dimensions');
end
T.A = A; T.B = B; T.E = E; T.c = c; T.C = C; T.D = D;
f = @(x, u, w) x * A' + u * B' + w * E' + repmat(c, size(x, 1), 1);
if strcmp(T.time.type, 'discrete_time')
    T.step = @(x, u, varargin) ddma.internal.point_eval(f, T, x, u, varargin{:});
    T.dynamics = f;
    T.known_part = [];
    dist = T.disturbance;
    T.successor_box = @(xl, xh, ul, uh) linear_box(A, B, E, c, dist, xl, xh, ul, uh);
elseif strcmp(T.time.type, 'continuous_time')
    T.vector_field = f;
    T.rhs = @(x, u, varargin) ddma.internal.point_eval(f, T, x, u, varargin{:});
else
    error('ddma:linear_system', 'time must be discrete_time or continuous_time');
end
end

function y = linear_output(C, D, x, u)
y = x * C';
if any(D(:))
    if nargin < 4
        error('ddma:linear_system', 'the output depends on the input (D ~= 0): give u');
    end
    y = y + u * D';
end
end

function [lo, hi] = linear_box(A, B, E, c, dist, xl, xh, ul, uh)
if size(E, 2) == 0
    wl = zeros(1, 0); wh = zeros(1, 0);
else
    sup = [];
    if ~isempty(dist), sup = dist.support; end
    if ~(isstruct(sup) && isfield(sup, 'box_hull'))
        error('ddma:linear_system', 'successor_box needs a disturbance support with a box hull');
    end
    hull = sup.box_hull();
    wl = hull.lo; wh = hull.hi;
end
if any(xl(:) > xh(:)) || any(ul(:) > uh(:))
    error('ddma:linear_system', 'successor_box needs lo <= hi');
end
k = size(xl, 1);
if any(isinf(xl(:)) & xl(:) == xh(:)) || any(isinf(ul(:)) & ul(:) == uh(:)) || ...
        any(isinf(wl(:)) & wl(:) == wh(:))
    error('ddma:linear_system', 'successor_box needs bounds that are not both +inf or both -inf');
end
mid = 0.5 * (xl + xh) * A' + 0.5 * (ul + uh) * B' + ...
      repmat(0.5 * (wl + wh) * E' + c, k, 1);
rad = 0.5 * (xh - xl) * abs(A)' + 0.5 * (uh - ul) * abs(B)' + ...
      repmat(0.5 * (wh - wl) * abs(E)', k, 1);
lo = mid - rad; hi = mid + rad;
rows = ~all(isfinite([xl, xh, ul, uh]), 2) | ~all(isfinite([wl, wh]));
if any(rows)
    % rows with an infinite bound: vertex form with 0 * inf = 0 (as Python; M1 review, C1)
    [l1, h1] = interval_image(A, xl, xh); [l2, h2] = interval_image(B, ul, uh);
    [l3, h3] = interval_image(E, wl, wh);
    vl = l1 + l2 + repmat(l3 + c, k, 1); vh = h1 + h2 + repmat(h3 + c, k, 1);
    lo(rows, :) = vl(rows, :); hi(rows, :) = vh(rows, :);
end
end

function [lo, hi] = interval_image(M, l, h)
% Range of v -> M v over the boxes [l(i,:), h(i,:)], with 0 * inf = 0.
r = size(l, 1); k = size(M, 1);
lo = zeros(r, k); hi = zeros(r, k);
for i = 1:r
    for j = 1:k
        pa = M(j, :) .* l(i, :); pb = M(j, :) .* h(i, :);
        pa(M(j, :) == 0) = 0; pb(M(j, :) == 0) = 0;
        lo(i, j) = sum(min(pa, pb)); hi(i, j) = sum(max(pa, pb));
    end
end
end
