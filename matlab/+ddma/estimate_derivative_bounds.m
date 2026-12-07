function [a_lo, a_hi, w, info] = estimate_derivative_bounds(Z, Y, n_lp_pairs, n_w_pairs, w_weight, pairs, n_lp_points)
%ESTIMATE_DERIVATIVE_BOUNDS Derivative and disturbance bounds from data (TAC Sec. IV).
%   [a_lo, a_hi, w, info] = ddma.estimate_derivative_bounds(Z, Y) with independent data
%   Y(k, :) in f(Z(k, :)) + [-w, w]. The K points are split at random into two disjoint
%   parts (the paper's D' and D''). Step 1, the linear program (32), runs on n_lp_pairs
%   (default 50000) random pairs of the n_lp_points points of D' (default
%   min(floor(K/2), 2*n_lp_pairs)) and gives a_lo(i, :), a_hi(i, :). Step 2, eq. (33), sets
%   w(i) from the K'' = K - n_lp_points points of D'': a fixed disjoint matching of
%   N = floor(K''/2) pairs, then random pairs of D'' up to n_w_pairs pairs in all
%   (default 1e6; none if n_w_pairs <= N).
%   info.n_scenarios = N is the number for ddma.scenario_confidence and
%   ddma.estimated_bounds_assumptions (Prop. 9 needs independent pairs, so not n_w_pairs;
%   the extra pairs keep the guarantee [elementary]: they can only raise w; R-0008).
%   w_weight (default 1) multiplies the disturbance term of the LP cost (the original
%   experiments used 50); any value keeps the guarantee, because step 1 uses other points.
%   pairs (optional) fixes the pairs: struct with 1-based index vectors a1, b1 (step 1),
%   a2, b2 (step 2) and n_scenarios (the first n_scenarios rows of a2, b2 are the
%   matching; they must be distinct points not used in a1, b1, chosen without looking at
%   the data values (this cannot be checked); 0 or absent: no guarantee).
%   info.lp_pairs = [a1 b1], info.w_pairs = [a2 b2]. a_lo, a_hi: m x n; w: 1 x m
%   (disturbance interval [-w, w]). Needs linprog or glpk.
%   Same as the Python estimate_derivative_bounds.
[K, n] = size(Z); m = size(Y, 2);
if size(Y, 1) ~= K
    error('ddma:estimate_derivative_bounds', 'Z has %d rows but Y has %d', K, size(Y, 1));
end
if nargin < 3 || isempty(n_lp_pairs), n_lp_pairs = 50000; end
if nargin < 4 || isempty(n_w_pairs), n_w_pairs = 1000000; end
if nargin < 5 || isempty(w_weight), w_weight = 1; end
if nargin < 6 || isempty(pairs)
    if nargin < 7 || isempty(n_lp_points), n_lp_points = min(floor(K / 2), 2 * n_lp_pairs); end
    n_lp_points = floor(n_lp_points); n_lp_pairs = floor(n_lp_pairs); n_w_pairs = floor(n_w_pairs);
    if n_lp_points < 2 || K - n_lp_points < 2
        error('ddma:estimate_derivative_bounds', ...
              'need at least 2 points for each step; got K = %d, n_lp_points = %d', K, n_lp_points);
    end
    [~, perm] = sort(rand(K, 1));
    D1 = perm(1:n_lp_points); D2 = perm(n_lp_points + 1:end);
    N = floor(numel(D2) / 2);
    ri = @(hi, c) ddma.internal.rand_int(1, hi, c, 1);
    a1 = D1(ri(n_lp_points, n_lp_pairs)); b1 = D1(ri(n_lp_points, n_lp_pairs));
    n_extra = max(n_w_pairs - N, 0);
    a2 = [D2(1:2:2 * N); D2(ri(numel(D2), n_extra))];
    b2 = [D2(2:2:2 * N); D2(ri(numel(D2), n_extra))];
    pairs = struct('a1', a1, 'b1', b1, 'a2', a2, 'b2', b2, 'n_scenarios', N);
end
if ~isfield(pairs, 'n_scenarios'), pairs.n_scenarios = 0; end
N = pairs.n_scenarios;
if ~isscalar(N) || N < 0 || N ~= floor(N) || N > numel(pairs.a2)
    error('ddma:estimate_derivative_bounds', ...
          'pairs.n_scenarios must be an integer in 0..numel(pairs.a2)');
end
if N > 0
    M = [pairs.a2(1:N); pairs.b2(1:N)];
    if numel(unique(M)) ~= 2 * N || any(ismember(M, [pairs.a1(:); pairs.b1(:)]))
        error('ddma:estimate_derivative_bounds', ...
              'the first n_scenarios step-2 pairs must use distinct points not used in step 1');
    end
end
dz1 = Z(pairs.a1, :) - Z(pairs.b1, :); P1 = max(dz1, 0); N1 = min(dz1, 0);
dY1 = Y(pairs.a1, :) - Y(pairs.b1, :);
n1 = size(dz1, 1);
% variables [a_lo (n), a_hi (n), w]: min sum_k (N_k a_lo + P_k a_hi) + 2 n1 w_weight w
% s.t. N_k a_lo + P_k a_hi + 2 w >= dY_k,  a_lo <= a_hi,  w >= 0
c = [sum(N1, 1), sum(P1, 1), 2 * n1 * w_weight]';
A = [-[N1, P1, 2 * ones(n1, 1)]; [eye(n), -eye(n), zeros(n, 1)]];
lb = [-inf(2 * n, 1); 0]; ub = inf(2 * n + 1, 1);
a_lo = zeros(m, n); a_hi = zeros(m, n); w = zeros(1, m);
for i = 1:m
    [x, ok] = ddma.internal.lp_solve(c, A, [-dY1(:, i); zeros(n, 1)], lb, ub);
    if ~ok, error('ddma:estimate_derivative_bounds', 'LP for output %d failed', i); end
    a_hi(i, :) = x(n + 1:2 * n)';
    a_lo(i, :) = min(x(1:n)', a_hi(i, :));   % a_lo <= a_hi up to solver tolerance
end
% step 2 in chunks, so that memory does not grow with K
chunk = 1000000;
for s = 1:chunk:numel(pairs.a2)
    k = s:min(s + chunk - 1, numel(pairs.a2));
    dz2 = Z(pairs.a2(k), :) - Z(pairs.b2(k), :); P2 = max(dz2, 0); N2 = min(dz2, 0);
    dY2 = Y(pairs.a2(k), :) - Y(pairs.b2(k), :);
    slack = dY2 - P2 * a_hi' - N2 * a_lo';
    w = max(w, 0.5 * max(slack, [], 1));
end
info = struct('n_scenarios', N, 'lp_pairs', [pairs.a1(:), pairs.b1(:)], ...
              'w_pairs', [pairs.a2(:), pairs.b2(:)]);
end
