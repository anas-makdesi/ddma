function O = mixed_monotone_reachability(f, bounds, W, varargin)
%MIXED_MONOTONE_REACHABILITY Reachable-set box from a decomposition function of Jacobian bounds.
%   O = ddma.mixed_monotone_reachability(f, bounds, W, 'n_w', [], 'continuous', false,
%   'tau', [], 'X', [], 'n_checks', 20, 'rtol', 1e-9, 'atol', 1e-11, 'name', ''): a
%   successor oracle (see ddma.monotone_reachability).
%   f(x, u, w): the one-step map F (discrete time) or the vector field (continuous time),
%   for rows. bounds: a ddma.jacobian_bounds that holds on the whole domain, or a handle
%   bounds(lo, hi, u) returning one with one set per row (n x n x k; local bounds); a
%   handle may be passed as a struct with fields fn, origin and certified (default false).
%   Discrete time (book Meyer et al. 2021 Prop. 4.2; TIRA Prop. 11): the box
%   [g(lo, w_lo, hi, w_hi), g(hi, w_hi, lo, w_lo)]. Continuous time (book Prop. 4.1; TIRA
%   Prop. 6): the state at tau of the embedding (x, x_hat)' = (g(x, w_lo, x_hat, w_hi),
%   g(x_hat, w_hi, x, w_lo)) from (lo, hi), integrated with ode45 (every disturbance signal
%   in W is covered). In continuous time the bounds must hold on the whole embedding box
%   [x(t), x_hat(t)] for t in [0, tau], which is stronger than the sources' invariant X
%   (literature erratum 67; global bounds: the sources' proof, local bounds or a checked X:
%   R-0037, new, reviewed). X ({lo, hi} or ddma.box): continuous time, the box on which the
%   bounds hold; a row whose embedding box leaves X at one of n_checks + 1 check times is
%   answered with a box around X (so a grid builder disables the pair). The evaluation
%   points are those of TIRA eqs. (6), (8) (ddma.decomposition_points). Same as the Python
%   ddma.interval_reachability.MixedMonotoneReachability.
if nargin < 3, W = []; end
o = ddma.internal.name_values(struct('n_w', [], 'continuous', false, 'tau', [], 'X', [], ...
    'n_checks', 20, 'rtol', 1e-9, 'atol', 1e-11, 'name', ''), varargin);
[bfun, borigin, bcert, global_b] = bounds_of(bounds);
n_w = o.n_w;
if isempty(n_w)
    if isempty(global_b)
        error('ddma:mixed_monotone_reachability', 'give n_w with callable bounds');
    end
    n_w = global_b.n_w;
end
[wlo, whi] = ddma.internal.ir_util('box', W, n_w);
if o.continuous && (isempty(o.tau) || ~(o.tau > 0))
    error('ddma:mixed_monotone_reachability', 'continuous time needs a period tau > 0');
end
Xb = [];
if ~isempty(o.X)
    if isstruct(o.X), Xb = {o.X.lo(:)', o.X.hi(:)'}; else, Xb = {o.X{1}(:)', o.X{2}(:)'}; end
end
integ = struct('solver', 'ode45', 'rtol', o.rtol, 'atol', o.atol);
B = 'meyer2021interval'; T = 'meyer2019tira';
pts = {ddma.citation(T, 'eqs. (6), (8) (evaluation points and shifts)'), ...
       ddma.citation(B, 'App. A (shifting a bounded variable)')};
if o.continuous
    sources = [{ddma.citation(B, 'Assumption 4.1, eqs. (4.1)-(4.2), Prop. 4.1'), ...
                ddma.citation(T, 'Assumption 5, eqs. (5)-(7), Prop. 6')}, pts];
    name = 'continuous-time mixed monotonicity';
    where = ['for all states of the box [x(t), x_hat(t)] of the embedding system for t in ' ...
        '[0, tau] (stronger than the sources'' invariant X: the embedding box can leave ' ...
        'X; checked against X at the integration''s check times when X is given), every ' ...
        'w in W (diagonal of dF/dx unconstrained)'];
else
    sources = [{ddma.citation(B, 'Assumption 4.2, eq. (4.5), Prop. 4.2'), ...
                ddma.citation(T, 'Assumption 10, Prop. 11')}, pts];
    name = 'discrete-time mixed monotonicity';
    where = 'on the box and every w in W';
end
if ~isempty(o.name), name = o.name; end
local = isempty(global_b);
st = ['dF/dx and dF/dw lie in the given bounds ' where];
if local, st = [st '; bounds per box (local)']; end
if ~isempty(borigin), st = [st '; from: ' borigin]; end
if local
    par = struct('n_w', n_w);
else
    par = struct('J_x', {{global_b.x_lo, global_b.x_hi}}, 'n_w', n_w);
end
res = {};
if o.continuous && (local || ~isempty(Xb)), res = {'R-0037'}; end
ba = ddma.assumption('jacobian_bounds', 'statement', st, 'parameters', par, ...
    'certified', bcert, 'source', sources{1}, 'results', res);
parts = {ba};
if o.continuous, parts{end + 1} = ddma.internal.ir_util('integration', integ, o.tau); end
asm = ddma.internal.ir_util('merge', 'mixed_monotone_reachability', parts, sources{1}, ...
    struct('n_w', n_w));
S = struct('f', f, 'bfun', bfun, 'n_w', n_w, 'wlo', wlo, 'whi', whi, ...
    'continuous', logical(o.continuous), 'tau', o.tau, 'X', {Xb}, 'n_checks', o.n_checks, ...
    'rtol', o.rtol, 'atol', o.atol, 'local_certified', local && bcert);
O = ddma.internal.ir_oracle(name, sources, @(lo, hi, u) image(S, lo, hi, u), asm);
O.continuous = S.continuous; O.tau = o.tau; O.n_w = n_w;
O.decomposition = @(x, w, xh, wh, u, P) ddma.internal.ir_decomposition(f, x, w, xh, wh, ...
    u, P{:});
O.points = @(lo, hi, u) points(S, lo, hi, u);
end

function [bfun, origin, cert, global_b] = bounds_of(b)
global_b = [];
if isa(b, 'function_handle')
    bfun = b; origin = ''; cert = false;
elseif isstruct(b) && isfield(b, 'fn')
    bfun = b.fn; origin = ''; cert = false;
    if isfield(b, 'origin'), origin = b.origin; end
    if isfield(b, 'certified'), cert = logical(b.certified); end
elseif isstruct(b) && isfield(b, 'type') && strcmp(b.type, 'jacobian_bounds')
    bfun = @(lo, hi, u) b; origin = b.origin; cert = b.certified; global_b = b;
else
    error('ddma:mixed_monotone_reachability', ['bounds must be a ddma.jacobian_bounds or ' ...
          'a handle returning one']);
end
end

function P = points(S, lo, hi, u)
k = size(lo, 1); n = size(lo, 2);
b = S.bfun(lo, hi, u);
if ~isstruct(b) || ~isfield(b, 'type') || ~strcmp(b.type, 'jacobian_bounds')
    error('ddma:mixed_monotone_reachability', 'the bounds callable must return a ddma.jacobian_bounds');
end
if S.local_certified && ~b.certified
    error('ddma:mixed_monotone_reachability', ['the callable''s bounds are marked ' ...
          'certified but it returned uncertified bounds; set certified = false']);
end
if b.n ~= n || b.n_w ~= S.n_w
    error('ddma:mixed_monotone_reachability', ...
          'Jacobian bounds do not match the state or disturbance dimension');
end
rep = @(a) repmat(a, [1, 1, k / size(a, 3)]);
[ax, hx] = ddma.decomposition_points(rep(b.x_lo), rep(b.x_hi), S.continuous);
if S.n_w
    [aw, hw] = ddma.decomposition_points(rep(b.w_lo), rep(b.w_hi));
else
    aw = zeros(n, 0, k); hw = false(n, 0, k);
end
P = {ax, hx, aw, hw};
end

function [ylo, yhi] = image(S, lo, hi, u)
if nargin < 4, u = []; end
n = size(lo, 2);
[lo, hi] = ddma.internal.ir_util('cells', lo, hi, n);
k = size(lo, 1);
u = ddma.internal.ir_util('inputs', u, k);
P = points(S, lo, hi, u);
wl = repmat(S.wlo, k, 1); wh = repmat(S.whi, k, 1);
g = @(x, w, xh, whh) ddma.internal.ir_decomposition(S.f, x, w, xh, whh, u, P{:});
if ~S.continuous
    a = g(lo, wl, hi, wh); b = g(hi, wh, lo, wl);
    if any(a(:) > b(:) + 1e-9 * (1 + abs(b(:))))
        error('ddma:mixed_monotone_reachability', ...
              'the decomposition gave lo > hi: the Jacobian bounds do not hold on this box');
    end
    [ylo, yhi] = ddma.internal.ir_util('widen', min(a, b), max(a, b));
    return
end
rhs = @(t, z) embed(g, reshape(z, k, 2 * n), n, wl, wh);
opts = odeset('RelTol', S.rtol, 'AbsTol', S.atol);
if isempty(S.X)
    [~, Z] = ode45(rhs, [0, S.tau], reshape([lo, hi], [], 1), opts);
    Z = Z(end, :);
else
    tt = linspace(0, S.tau, max(2, S.n_checks + 1));
    two = numel(tt) == 2;
    if two, tt = [0, S.tau / 2, S.tau]; end   % ode45 reads two times as [t0 tf]
    [~, Z] = ode45(rhs, tt, reshape([lo, hi], [], 1), opts);
    if two, Z = Z([1 end], :); end
end
Yend = reshape(Z(end, :), k, 2 * n);
ylo = Yend(:, 1:n); yhi = Yend(:, n + 1:end);
ok = all(ylo <= yhi + 1e-9 * (1 + abs(yhi)), 2);
if ~isempty(S.X)
    Xlo = S.X{1}; Xhi = S.X{2};
    s_lo = 2e-12 * (1 + abs(Xlo)); s_hi = 2e-12 * (1 + abs(Xhi));
    for t = 1:size(Z, 1)
        Y = reshape(Z(t, :), k, 2 * n);
        ok = ok & all(Y(:, 1:n) >= Xlo - s_lo, 2) & all(Y(:, n + 1:end) <= Xhi + s_hi, 2);
    end
end
[ylo, yhi] = deal(min(ylo, yhi), max(ylo, yhi));
[ylo, yhi] = ddma.internal.ir_util('widen', ylo, yhi);
if any(~ok)
    if isempty(S.X)
        error('ddma:mixed_monotone_reachability', ...
              'the embedding inverted a box: the Jacobian bounds do not hold');
    end
    pad = 1 + (S.X{2} - S.X{1});
    ylo(~ok, :) = repmat(S.X{1} - pad, sum(~ok), 1);
    yhi(~ok, :) = repmat(S.X{2} + pad, sum(~ok), 1);
end
end

function dz = embed(g, Z, n, wl, wh)
x = Z(:, 1:n); xh = Z(:, n + 1:end);
dz = reshape([g(x, wl, xh, wh), g(xh, wh, x, wl)], [], 1);
end
