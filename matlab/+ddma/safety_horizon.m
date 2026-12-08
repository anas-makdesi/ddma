function H = safety_horizon(A, safe, backend)
%SAFETY_HORIZON Finite-horizon safety with step-indexed safe sets.
%   H = ddma.safety_horizon(A, safe) for a grid abstraction A (the fields ddma.safety reads)
%   and safe ((N + 1) x nQ logical, row k + 1 the cells allowed at step k). Backward
%   recursion W_N = S_N, W_k = S_k and {q : some enabled p has every successor cell in
%   W_(k+1)}; from a cell of W_0 the controller keeps every run of the abstraction in S_k at
%   each step k <= N, and so every run of a system related by a feedback refinement relation
%   (the standard backward recursion for a bounded-horizon safety game; instance of Reissig
%   et al. 2017, Thm. VI.3 with the step counter as controller state; direct induction in
%   R-0036, Theorem 2 [elementary]). H: struct with abstraction, domains ((N + 1) x nQ),
%   horizon N and handles allowed_row(q, k) (logical over the input points, q 1-based, k the
%   step 0..N; at k = N every enabled input), allowed_inputs(q, k) (1-based indices) and
%   winning_fraction(k). backend as in ddma.box_all_in. Python ddma.safety_horizon and
%   ddma.HorizonController.
if nargin < 3, backend = 'auto'; end
nQ = prod(A.shapeX);
safe = logical(safe);
if ~ismatrix(safe) || size(safe, 2) ~= nQ
    error('ddma:safety_horizon', 'safe must be (N + 1) x %d', nQ);
end
D = false(size(safe));
N = size(safe, 1) - 1;
D(N + 1, :) = safe(N + 1, :);
for k = N - 1:-1:0
    if ~any(D(k + 2, :)), break; end
    good = ddma.box_all_in(A, D(k + 2, :), backend);
    D(k + 1, :) = safe(k + 1, :) & any(good, 2)';
end
H = struct('type', 'horizon_controller', 'domains', D, 'horizon', N);
H.abstraction = A;
H.allowed_row = @(q, k) allowed_row(A, D, N, q, k);
H.allowed_inputs = @(q, k) find(allowed_row(A, D, N, q, k));
H.winning_fraction = @(varargin) frac(D, varargin{:});
end

function r = allowed_row(A, D, N, q, k)
r = false(1, size(A.enabled, 2));
if k < 0 || k > N || ~D(k + 1, q), return, end
r = logical(A.enabled(q, :));
if k == N, return, end
W = D(k + 2, :);
sh = A.shapeX; n = numel(sh);
mult = [1 cumprod(sh(1:end-1))];
for p = find(r)
    f = double(squeeze(A.first(q, p, :)))'; g = double(squeeze(A.last(q, p, :)))';
    idx = ddma.all_subs(g - f + 1);
    idx = bsxfun(@plus, idx, f) * mult' + 1;
    r(p) = all(W(idx));
end
if n == 0, r(:) = false; end
end

function v = frac(D, k)
if nargin < 2, k = 0; end
v = mean(D(k + 1, :));
end
