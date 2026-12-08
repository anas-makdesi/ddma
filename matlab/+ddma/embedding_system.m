function E = embedding_system(F, varargin)
%EMBEDDING_SYSTEM The embedding system of an inclusion function: a deterministic system on boxes.
%   E = ddma.embedding_system(F, 'time', 'discrete', 'tau', [], 'W', [], 'X', [], 'U', [],
%   'method', 'rk4', 'substeps', 10, 'name', '') for F a ddma.inclusion_function of the
%   concrete f(x, u, w) (x+ = f or xdot = f):
%   - time 'discrete': the next box is F of the current boxes (Makdesi et al., IFAC 2026,
%     Sec. 4.1, eqs. (3)-(4) with Def. 3, the inclusion property);
%   - time 'continuous': the embedding vector field (Harapanahalli, Jafarpour and Coogan,
%     ADHS 2024, eq. (2); Jafarpour et al., TAC 2024, eq. (13)): coordinate i of the lower
%     (upper) bound from F on the face of the box where x_i is smallest (largest),
%     integrated over the period tau with method 'euler' or 'rk4' and substeps steps.
%   W: the disturbance box (ddma.box or {lo, hi}), required when F has disturbances. X: the
%   state box on which F is assumed ([]: everywhere); an abstract input whose next box (or,
%   in continuous time, any integration stage) leaves X is not enabled. U: the input box.
%   Containment: for every initial state in the box and every disturbance in W the
%   concrete state stays in the embedding box (Jafarpour et al., TAC 2024, Prop. 5, in
%   continuous time; the inclusion property in discrete time).
%
%   E is a system record (class 'EmbeddingSystem'): state space ddma.interval_pairs(n_x, X)
%   (points [lo, hi]), inputs ddma.interval_pairs(n_u, U), outputs ddma.box_subsets(X),
%   output(z) the ddma.box [lo, hi]; fields inclusion, n_x, n_u, n_w, W, X, U, tau, method,
%   substeps, continuous; handles
%     [lo, hi] = E.successor(x_lo, x_hi, u_lo, u_hi[, check_X])  next boxes (k x n_x),
%         widened by a relative 1e-12 (floating point, not outward rounding); with check_X
%         (default true) a row whose box leaves X is returned empty (lo = Inf, hi = -Inf);
%     z1 = E.step(z, v)          rows [lo, hi] and input boxes v = [u_lo, u_hi];
%     [dlo, dhi] = E.field(x_lo, x_hi, u_lo, u_hi), E.vector_field(z, v)  (continuous);
%     [lo, hi] = E.trajectory(x_lo, x_hi, u_lo, u_hi, steps)  (steps + 1) x n_x, constant
%         input box or one row per step; the rest is empty once a box leaves X;
%     [ylo, yhi] = E.box_image(clo, chi, u)  the box form that grid builders read (no check
%         against X; continuous time: a row whose integration left X is returned as a box
%         around X, so the builder disables it);
%     E.containment_guarantee    one step's containment (claim 'model_containment').
%   ddma.as_abstraction(E, concrete) gives the record with the relation (alternating
%   simulation, output inclusion; IFAC 2026 Prop. 1, R-0034 with disturbance or in
%   continuous time); ddma.build_embedding_abstraction the grid route.
%   Python ddma.embedding.EmbeddingSystem.
d = struct('time', 'discrete', 'tau', [], 'W', [], 'X', [], 'U', [], 'method', 'rk4', ...
           'substeps', 10, 'name', '');
o = ddma.internal.name_values(d, varargin);
if ~(isstruct(F) && isfield(F, 'type') && strcmp(F.type, 'inclusion_function'))
    error('ddma:embedding_system', 'F must be a ddma.inclusion_function');
end
if F.n_out ~= F.n_x
    error('ddma:embedding_system', 'an embedding needs an inclusion function with n_out == n_x');
end
if ~any(strcmp(o.time, {'discrete', 'continuous'}))
    error('ddma:embedding_system', 'time must be ''discrete'' or ''continuous''');
end
ct = strcmp(o.time, 'continuous');
if ct && ~(~isempty(o.tau) && o.tau > 0)
    error('ddma:embedding_system', 'a continuous-time embedding needs a sampling period tau > 0');
end
if ~any(strcmp(o.method, {'euler', 'rk4'}))
    error('ddma:embedding_system', 'method must be ''euler'' or ''rk4''');
end
if ~isscalar(o.substeps) || o.substeps < 1 || o.substeps ~= round(o.substeps)
    error('ddma:embedding_system', 'substeps must be an integer >= 1');
end
nx = F.n_x; nu = F.n_u; nw = F.n_w;
if nw && isempty(o.W)
    error('ddma:embedding_system', 'W is required when the inclusion function has disturbances');
end
W = []; U = [];
if nw, W = es_box_of(o.W, nw, 'W'); end
X = es_box_of(o.X, nx, 'X');
if nu, U = es_box_of(o.U, nu, 'U'); end
if ct, tm = ddma.continuous_time(); else, tm = ddma.discrete_time(o.tau); end
ss = ddma.interval_pairs(nx, X);
E = ddma.system_record('state_space', ss, 'input_space', ddma.interval_pairs(nu, U), ...
    'output_space', ddma.box_subsets(X), 'initial', ss, 'time', tm, 'name', o.name, ...
    'class', 'EmbeddingSystem', 'output', @(z) ddma.box(z(1:nx), z(nx + 1:2 * nx)));
E.output_name = 'box';
E.inclusion = F;
E.n_x = nx; E.n_u = nu; E.n_w = nw;
E.W = W; E.X = X; E.U = U;
E.tau = o.tau; E.method = o.method; E.substeps = double(o.substeps); E.continuous = ct;
D = E;   % the data the handles read
E.successor = @(varargin) es_successor(D, varargin{:});
E.step = @(z, varargin) es_step(D, z, varargin{:});
E.trajectory = @(varargin) es_trajectory(D, varargin{:});
E.box_image = @(clo, chi, u) es_box_image(D, clo, chi, u);
if ct
    E.field = @(varargin) es_field(D, varargin{:});
    E.vector_field = @(z, varargin) es_vector_field(D, z, varargin{:});
end
E.assumptions = es_embedding_assumptions(D);
E.containment_guarantee = es_containment(D, E.assumptions);
end

% ------------------------------------------------------------------------ construction

function B = es_box_of(b, n, name)
if isempty(b), B = []; return, end
if iscell(b), lo = b{1}; hi = b{2}; else, lo = b.lo; hi = b.hi; end
lo = double(lo(:)'); hi = double(hi(:)');
if isscalar(lo), lo = repmat(lo, 1, n); end
if isscalar(hi), hi = repmat(hi, 1, n); end
if numel(lo) ~= n || numel(hi) ~= n
    error('ddma:embedding_system', '%s must have dimension %d', name, n);
end
if any(lo > hi), error('ddma:embedding_system', '%s needs lo <= hi', name); end
B = ddma.box(lo, hi);
end

% ------------------------------------------------------------------------ dynamics

function [lo, hi] = es_widen(lo, hi)
% relative outward margin 1e-12 (Python MARGIN): rounding of the inclusion function
lo = lo - 1e-12 * (1 + abs(lo)); hi = hi + 1e-12 * (1 + abs(hi));
end

function [u_lo, u_hi] = es_inputs(E, k, u_lo, u_hi)
if ~E.n_u, u_lo = []; u_hi = []; return, end
u_lo = es_rows(u_lo, k, E.n_u, 'u_lo');
if isempty(u_hi), u_hi = u_lo; else, u_hi = es_rows(u_hi, k, E.n_u, 'u_hi'); end
if any(u_lo(:) > u_hi(:)), error('ddma:embedding_system', 'input boxes need u_lo <= u_hi'); end
if ~isempty(E.U) && (any(any(bsxfun(@lt, u_lo, E.U.lo))) || any(any(bsxfun(@gt, u_hi, E.U.hi))))
    error('ddma:embedding_system', 'input boxes must lie in U');
end
end

function a = es_rows(a, k, n, name)
if isempty(a), a = zeros(1, n); end
a = double(a);
if size(a, 2) ~= n
    error('ddma:embedding_system', '%s must have %d columns, got %d', name, n, size(a, 2));
end
if size(a, 1) == 1 && k > 1, a = repmat(a, k, 1); end
if size(a, 1) ~= k
    error('ddma:embedding_system', '%s must have %d rows, got %d', name, k, size(a, 1));
end
end

function [lo, hi] = es_img(E, x_lo, x_hi, u_lo, u_hi)
k = size(x_lo, 1);
if E.n_w
    [lo, hi] = E.inclusion.image(x_lo, x_hi, u_lo, u_hi, repmat(E.W.lo, k, 1), ...
        repmat(E.W.hi, k, 1));
else
    [lo, hi] = E.inclusion.image(x_lo, x_hi, u_lo, u_hi);
end
end

function [d_lo, d_hi] = es_field(E, x_lo, x_hi, u_lo, u_hi)
% embedding vector field (ADHS 2024, eq. (2)): two calls of F with k n_x rows
if nargin < 4, u_lo = []; end
if nargin < 5, u_hi = []; end
[k, n] = size(x_lo);
[u_lo, u_hi] = es_inputs(E, k, u_lo, u_hi);
% row r = (box b, coordinate i), coordinate fastest as in Python's np.repeat
idx = kron((1:k)', ones(n, 1));
mask = repmat(logical(eye(n)), k, 1);
lo_rep = x_lo(idx, :); hi_rep = x_hi(idx, :);
hi_face = hi_rep; hi_face(mask) = lo_rep(mask);   % lower faces: hi_i := lo_i
lo_face = lo_rep; lo_face(mask) = hi_rep(mask);   % upper faces: lo_i := hi_i
if E.n_u, ul = u_lo(idx, :); uh = u_hi(idx, :); else, ul = []; uh = []; end
[f_lo, ~] = es_img(E, lo_rep, hi_face, ul, uh);
[~, f_hi] = es_img(E, lo_face, hi_rep, ul, uh);
fl = f_lo.'; fh = f_hi.'; m = mask.';
d_lo = reshape(fl(m), n, k).'; d_hi = reshape(fh(m), n, k).';
end

function dz = es_vector_field(E, z, v)
if nargin < 3, v = []; end
[u_lo, u_hi] = es_split_v(E, size(z, 1), v);
[d_lo, d_hi] = es_field(E, z(:, 1:E.n_x), z(:, E.n_x + 1:end), u_lo, u_hi);
dz = [d_lo, d_hi];
end

function [u_lo, u_hi] = es_split_v(E, k, v)
if ~E.n_u, u_lo = []; u_hi = []; return, end
v = es_rows(v, k, 2 * E.n_u, 'v');
u_lo = v(:, 1:E.n_u); u_hi = v(:, E.n_u + 1:end);
end

function ok = es_inside(E, lo, hi)
% rows whose box lies in X, up to the rounding slack 2e-12 (relative) of the grid builders
if isempty(E.X), ok = true(size(lo, 1), 1); return, end
s_lo = 2e-12 * (1 + abs(E.X.lo)); s_hi = 2e-12 * (1 + abs(E.X.hi));
ok = all(bsxfun(@ge, lo, E.X.lo - s_lo), 2) & all(bsxfun(@le, hi, E.X.hi + s_hi), 2);
end

function [lo, hi, ok] = es_flow(E, x_lo, x_hi, u_lo, u_hi)
% integrate the embedding over tau; ok false where an intermediate box left X or inverted
h = E.tau / E.substeps;
lo = x_lo; hi = x_hi;
ok = es_inside(E, lo, hi);
for s = 1:E.substeps
    [k1l, k1h, ok] = es_stage(E, lo, hi, u_lo, u_hi, ok);
    if strcmp(E.method, 'euler')
        lo = lo + h * k1l; hi = hi + h * k1h;
    else
        [k2l, k2h, ok] = es_stage(E, lo + 0.5 * h * k1l, hi + 0.5 * h * k1h, u_lo, u_hi, ok);
        [k3l, k3h, ok] = es_stage(E, lo + 0.5 * h * k2l, hi + 0.5 * h * k2h, u_lo, u_hi, ok);
        [k4l, k4h, ok] = es_stage(E, lo + h * k3l, hi + h * k3h, u_lo, u_hi, ok);
        lo = lo + h / 6 * (k1l + 2 * k2l + 2 * k3l + k4l);
        hi = hi + h / 6 * (k1h + 2 * k2h + 2 * k3h + k4h);
    end
    ok = ok & ~any(lo > hi, 2);
    l = min(lo, hi); hi = max(lo, hi); lo = l;
    ok = ok & es_inside(E, lo, hi);
end
end

function [dl, dh, ok] = es_stage(E, a, b, u_lo, u_hi, ok)
% a stage whose box inverted is an integration failure (the row is not enabled); it is
% evaluated on the sorted box meanwhile; every stage box must stay in X too
ok = ok & all(a <= b, 2);
l = min(a, b); b = max(a, b); a = l;
ok = ok & es_inside(E, a, b);
if ~isempty(E.X)   % evaluate the field only on boxes inside X
    a = min(max(a, E.X.lo), E.X.hi); b = min(max(b, E.X.lo), E.X.hi);
end
[dl, dh] = es_field(E, a, b, u_lo, u_hi);
end

function [lo, hi] = es_successor(E, x_lo, x_hi, u_lo, u_hi, check_X)
if nargin < 4, u_lo = []; end
if nargin < 5, u_hi = []; end
if nargin < 6, check_X = true; end
x_lo = double(x_lo); x_hi = double(x_hi);
k = size(x_lo, 1);
if ~isequal(size(x_hi), size(x_lo)) || size(x_lo, 2) ~= E.n_x || any(x_lo(:) > x_hi(:))
    error('ddma:embedding_system', 'boxes must have size k x %d with lo <= hi', E.n_x);
end
[u_lo, u_hi] = es_inputs(E, k, u_lo, u_hi);
if E.continuous
    [lo, hi, ok] = es_flow(E, x_lo, x_hi, u_lo, u_hi);
else
    [lo, hi] = es_img(E, x_lo, x_hi, u_lo, u_hi);
    ok = true(k, 1);
end
[lo, hi] = es_widen(lo, hi);
if ~check_X, return, end
ok = ok & es_inside(E, lo, hi);
lo(~ok, :) = Inf; hi(~ok, :) = -Inf;
end

function z1 = es_step(E, z, v)
if nargin < 3, v = []; end
[u_lo, u_hi] = es_split_v(E, size(z, 1), v);
[lo, hi] = es_successor(E, z(:, 1:E.n_x), z(:, E.n_x + 1:end), u_lo, u_hi);
z1 = [lo, hi];
end

function [out_lo, out_hi] = es_trajectory(E, x_lo, x_hi, u_lo, u_hi, steps)
if nargin < 4, u_lo = []; end
if nargin < 5, u_hi = []; end
if nargin < 6, steps = 1; end
lo = reshape(double(x_lo), 1, E.n_x); hi = reshape(double(x_hi), 1, E.n_x);
out_lo = inf(steps + 1, E.n_x); out_hi = -inf(steps + 1, E.n_x);
out_lo(1, :) = lo; out_hi(1, :) = hi;
if isempty(u_hi), u_hi = u_lo; end
for t = 1:steps
    [lo, hi] = es_successor(E, lo, hi, es_at(E, u_lo, t), es_at(E, u_hi, t));
    if any(lo > hi), break, end
    out_lo(t + 1, :) = lo; out_hi(t + 1, :) = hi;
end
end

function a = es_at(E, a, t)
if isempty(a) || ~E.n_u, return, end
if size(a, 1) > 1, a = a(t, :); end
end

function [ylo, yhi] = es_box_image(E, clo, chi, u)
% the box form for grid builders (Python _EmbeddingBoxDynamics.box_image)
if ~E.n_u, u = []; end
if ~E.continuous
    [ylo, yhi] = es_successor(E, clo, chi, u, u, false);
    return
end
[u_lo, u_hi] = es_inputs(E, size(clo, 1), u, u);
[ylo, yhi, ok] = es_flow(E, double(clo), double(chi), u_lo, u_hi);
[ylo, yhi] = es_widen(ylo, yhi);
if ~isempty(E.X)   % a finite box around X with a margin: the builder disables it
    pad = 1 + (E.X.hi - E.X.lo);
    ylo(~ok, :) = repmat(E.X.lo - pad, sum(~ok), 1);
    yhi(~ok, :) = repmat(E.X.hi + pad, sum(~ok), 1);
else
    ylo(~ok, :) = -Inf; yhi(~ok, :) = Inf;
end
end

% ------------------------------------------------------------------------ guarantees

function A = es_embedding_assumptions(E)
if isempty(E.X), dom = 'R^n x U x W'; else, dom = 'X x U x W'; end
A = {E.inclusion.assumption(dom)};
if E.continuous
    A{end + 1} = ddma.assumption('embedding_integration', 'statement', sprintf( ...
        ['the %s integration of the embedding ODE with %d steps per tau = %g gives its ' ...
         'exact flow (or an outer bound of it); not interval-verified, and intermediate ' ...
         'times between integration nodes are not checked against X; f is assumed locally ' ...
         'Lipschitz (unique solutions; needed for the containment, R-0034)'], E.method, ...
        E.substeps, E.tau), 'origin', 'given', 'parameters', struct('method', E.method, ...
        'substeps', E.substeps), 'certified', false);
end
end

function g = es_containment(E, A)
src = {E.inclusion.source};
if E.continuous
    src{end + 1} = ddma.citation('jafarpour2024interaction', ...
        'eq. (13), Prop. 5 (reachability via embedding systems)');
    note = 'continuous time: Prop. 5 of the cited source for the exact flow';
else
    note = 'discrete time: the inclusion property (Def. 3 of makdesi2026embeddings)';
end
g = ddma.guarantee(ddma.claim('model_containment'), 'assumptions', A, 'sources', src, ...
    'note', [note, '; floating point, widened by a relative 1e-12']);
end
