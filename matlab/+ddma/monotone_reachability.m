function O = monotone_reachability(successor, eps_, delta, W, varargin)
%MONOTONE_REACHABILITY Reachable-set box of a system monotone with respect to orthants.
%   O = ddma.monotone_reachability(successor, eps, delta, W, 'continuous', false, 'tau', [],
%   'integration', [], 'origin', '', 'certified', true): a successor oracle (struct with
%   box_image(lo, hi, u), successor_box, assumption, guarantee, name, sources) giving two
%   successors at opposite corners of the state and disturbance boxes (Meyer, Devonport and
%   Arcak, book 2021, Prop. 3.1 in discrete time, Prop. 3.2 in continuous time; TIRA 2019
%   App. A, Prop. 13); the box is the tight one.
%   successor: the one-step map F(x, u, w) (discrete time) or the flow over the period with
%   w held (continuous time; a ddma.ode_flow struct or a handle). eps (n), delta (n_w; []
%   for none): the orthants (see ddma.orthant_signs). W: {w_lo, w_hi} or a ddma.box ([]
%   without disturbance). A continuous-time successor that is not exact carries an
%   uncertified integration assumption. Same as the Python
%   ddma.interval_reachability.MonotoneReachability.
if nargin < 3, delta = []; end
if nargin < 4, W = []; end
o = ddma.internal.name_values(struct('continuous', false, 'tau', [], 'integration', [], ...
    'origin', '', 'certified', true), varargin);
eps_ = double(eps_(:)'); delta = double(delta(:)');
if ~all(ismember(eps_, [0 1])) || ~all(ismember(delta, [0 1]))
    error('ddma:monotone_reachability', 'eps and delta must be 0/1 vectors');
end
n = numel(eps_); n_w = numel(delta);
[wlo, whi] = ddma.internal.ir_util('box', W, n_w);
if o.continuous
    [map, tau, integ] = ddma.internal.ir_flow(successor, o.tau, o.integration);
else
    [map, tau] = ddma.internal.ir_flow(successor, o.tau); integ = [];
end
B = 'meyer2021interval';
if o.continuous
    name = 'monotone (continuous time)';
    sources = {ddma.citation(B, 'Assumption 3.2, Prop. 3.2 (continuous-time monotonicity)'), ...
               ddma.citation('meyer2019tira', 'App. A, Assumption 12, Prop. 13')};
    where = 'on an invariant state space X containing the solutions, over [0, tau], for every w in W';
    diag_txt = ')';
else
    name = 'monotone (discrete time)';
    sources = {ddma.citation(B, 'Assumption 3.1, Prop. 3.1 (discrete-time monotonicity)')};
    where = 'on the boxes used, for every w in W';
    diag_txt = '; and i = j)';
end
st = ['(-1)^(eps_i + eps_j) dF_i/dx_j >= 0 (i != j' diag_txt ...
      ' and (-1)^(eps_i + delta_k) dF_i/dw_k >= 0 ' where];
if ~isempty(o.origin), st = [st '; from: ' o.origin]; end
par = struct('eps', eps_, 'delta', delta);
sign = ddma.assumption('orthant_monotone', 'statement', st, 'parameters', par, ...
    'certified', o.certified, 'source', sources{1});
parts = {sign};
if o.continuous && ~isempty(integ)
    parts{end + 1} = ddma.internal.ir_util('integration', integ, tau);
end
asm = ddma.internal.ir_util('merge', 'monotone_reachability', parts, sources{1}, par);
O = ddma.internal.ir_oracle(name, sources, @(lo, hi, u) image(map, eps_, delta, wlo, whi, ...
    n, lo, hi, u), asm);
O.eps = eps_; O.delta = delta; O.continuous = logical(o.continuous); O.tau = tau;
end

function [ylo, yhi] = image(map, e, d, wlo, whi, n, lo, hi, u)
if nargin < 9, u = []; end
[lo, hi] = ddma.internal.ir_util('cells', lo, hi, n);
k = size(lo, 1);
u = ddma.internal.ir_util('inputs', u, k);
e = logical(e); d = logical(d);
ax = lo; ax(:, e) = hi(:, e); bx = hi; bx(:, e) = lo(:, e);
aw = repmat(wlo, k, 1); aw(:, d) = repmat(whi(d), k, 1);
bw = repmat(whi, k, 1); bw(:, d) = repmat(wlo(d), k, 1);
both = map([ax; bx], [u; u], [aw; bw]);
ya = both(1:k, :); yb = both(k + 1:end, :);
[ylo, yhi] = ddma.internal.ir_util('widen', min(ya, yb), max(ya, yb));
end
