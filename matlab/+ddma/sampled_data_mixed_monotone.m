function O = sampled_data_mixed_monotone(flow, sensitivity, W, varargin)
%SAMPLED_DATA_MIXED_MONOTONE Mixed monotonicity of the sampled flow from sensitivity bounds.
%   O = ddma.sampled_data_mixed_monotone(flow, sensitivity, W, 'n_w', [], 'tau', []): a
%   successor oracle (see ddma.monotone_reachability) with two evaluations of the
%   decomposition function of the sampled flow (Meyer et al. book 2021 Prop. 5.1, eqs.
%   (5.3)-(5.4); TIRA Prop. 9; Meyer, Coogan and Arcak 2018). flow: the state at tau with
%   u and w CONSTANT over the period (ddma.ode_flow struct or a handle). sensitivity: a
%   ddma.jacobian_bounds of dPhi(tau)/dx0 and dPhi(tau)/dw over the boxes (book
%   Assumption 5.1), or a handle (lo, hi, u) -> bounds per row; from
%   ddma.sensitivity_bounds_interval (sound) or ddma.sensitivity_bounds_sampled (not a
%   bound). W: box of constant disturbances. Same as the Python
%   ddma.interval_reachability.SampledDataMixedMonotone.
if nargin < 3, W = []; end
o = ddma.internal.name_values(struct('n_w', [], 'tau', []), varargin);
[map, tau, integ] = ddma.internal.ir_flow(flow, o.tau);
n_w = o.n_w;
s = [];
if isstruct(sensitivity) && isfield(sensitivity, 'type') && ...
        strcmp(sensitivity.type, 'jacobian_bounds')
    s = sensitivity;
    if isempty(n_w), n_w = s.n_w; end
elseif isempty(n_w)
    error('ddma:sampled_data_mixed_monotone', 'give n_w with callable sensitivity bounds');
end
if isempty(s)
    cert = isstruct(sensitivity) && isfield(sensitivity, 'certified') && sensitivity.certified;
    origin = '';
    if isstruct(sensitivity) && isfield(sensitivity, 'origin'), origin = sensitivity.origin; end
else
    cert = s.certified; origin = s.origin;
end
dt = ddma.mixed_monotone_reachability(map, sensitivity, W, 'n_w', n_w);
B = 'meyer2021interval';
sd = ddma.citation(B, 'Assumption 5.1, eqs. (5.1)-(5.3), Prop. 5.1');
sources = {sd, ddma.citation('meyer2019tira', 'Assumption 8, eq. (8), Prop. 9'), ...
    ddma.citation('meyer2019tira', 'eqs. (6), (8) (evaluation points and shifts)'), ...
    ddma.citation(B, 'App. A (shifting a bounded variable)')};
st = ['the sensitivities dPhi(tau)/dx0 and dPhi(tau)/dw lie in the given bounds for every ' ...
      'initial state of the box and every constant w in W; the disturbance is constant ' ...
      'over each period'];
if ~isempty(origin), st = [st '; from: ' origin]; end
if cert, org = 'given'; else, org = 'estimated'; end
sens = ddma.assumption('sensitivity_bounds', 'statement', st, 'origin', org, ...
    'parameters', struct('n_w', n_w), 'certified', cert, 'source', sd);
parts = {sens};
if ~isempty(integ), parts{end + 1} = ddma.internal.ir_util('integration', integ, tau); end
asm = ddma.internal.ir_util('merge', 'sampled_data_mixed_monotone', parts, sd, ...
    struct('n_w', n_w));
O = ddma.internal.ir_oracle('sampled-data mixed monotonicity', sources, dt.box_image, asm);
O.tau = tau; O.n_w = n_w;
end
