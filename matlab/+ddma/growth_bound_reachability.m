function O = growth_bound_reachability(flow, growth, W, varargin)
%GROWTH_BOUND_REACHABILITY Centre successor plus or minus a growth bound (interval reachability).
%   O = ddma.growth_bound_reachability(flow, growth, W, 'n_w', 0, 'tau', [], 'assumption',
%   []): a successor oracle (see ddma.monotone_reachability) giving
%   [Phi(tau; x*, w*) - G, Phi(tau; x*, w*) + G] with G = growth(half-widths, u) (Meyer et
%   al. book 2021 Sec. 6.1, 6.3; TIRA Prop. 4), x* and w* the centres of the box and of W.
%   flow: the flow over the period with u and w constant (ddma.ode_flow struct or handle).
%   growth(r, u) -> 1 x n covering every disturbance signal in W, e.g.
%   @(r, u) ddma.lipschitz_growth_bound(L, tau, w_bar, r, u) (Reissig et al. 2017 Thm.
%   VIII.5). assumption: the growth bound's hypothesis (default an uncertified
%   'growth_bound' assumption). Same as the Python
%   ddma.interval_reachability.GrowthBoundReachability.
if nargin < 3, W = []; end
o = ddma.internal.name_values(struct('n_w', 0, 'tau', [], 'assumption', []), varargin);
[map, tau, integ] = ddma.internal.ir_flow(flow, o.tau);
[wlo, whi] = ddma.internal.ir_util('box', W, o.n_w);
B = 'meyer2021interval';
gr = ddma.citation(B, 'Sec. 6.1, Prop. 6.1; Assumption 6.3, Prop. 6.3, eq. (6.5)');
sources = {gr, ddma.citation('meyer2019tira', 'Assumption 3, eq. (4), Prop. 4'), ...
    ddma.citation('reissig2017feedback', 'Thm. VIII.5')};
gb = o.assumption;
if isempty(gb)
    gb = ddma.assumption('growth_bound', 'statement', ['beta(r, u) bounds |Phi(tau; x0, u, ' ...
        'w) - Phi(tau; x*, u, w*)| for |x0 - x*| <= r and every disturbance signal in W ' ...
        '([meyer2019tira] eq. (4), Prop. 4)'], 'certified', false);
end
parts = {gb};
if ~isempty(integ), parts{end + 1} = ddma.internal.ir_util('integration', integ, tau); end
asm = ddma.internal.ir_util('merge', 'growth_bound_reachability', parts, gr);
O = ddma.internal.ir_oracle('growth bound', sources, ...
    @(lo, hi, u) image(map, growth, wlo, whi, lo, hi, u), asm);
O.tau = tau;
end

function [ylo, yhi] = image(map, growth, wlo, whi, lo, hi, u)
if nargin < 7, u = []; end
n = size(lo, 2);
[lo, hi] = ddma.internal.ir_util('cells', lo, hi, n);
k = size(lo, 1);
u = ddma.internal.ir_util('inputs', u, k);
c = (lo + hi) / 2;
y = map(c, u, repmat((wlo + whi) / 2, k, 1));
r = (hi - lo) / 2;
G = zeros(k, n);
for i = 1:k
    if size(u, 2), ui = u(i, :); else, ui = []; end
    G(i, :) = reshape(growth(r(i, :), ui), 1, n);
end
[ylo, yhi] = ddma.internal.ir_util('widen', y - G, y + G);
end
