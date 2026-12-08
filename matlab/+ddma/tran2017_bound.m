function b = tran2017_bound(bt, X0, U, constant)
%TRAN2017_BOUND The a priori peak error bound of Tran et al. 2017 (continuous time).
%   b = ddma.tran2017_bound(bt, X0, U, constant) for a continuous-time bt =
%   ddma.balanced_truncation(T, k): epsilon_i = e1_i + e2 [tran2017order] with
%   - Thm. 3: e2 = ||g - g_r||_1 ||u||_inf, ||u||_inf the largest Euclidean norm of a point
%     of U, and the impulse-response (L1) bound chosen by constant:
%     'lam1992' (default): 2 sum_{j=k+1}^n (4j - 3) sigma_j [lam1992l1], Cor. 3.1, Rem. 3.2
%     (L1 norm of the largest singular value: Euclidean norms on input and output);
%     'tran2017': 2 sum_{j=k+1}^n (2j - 1) sigma_j as printed in Thm. 3 (quoted from
%     Obinata and Anderson, not read by ddma: recorded as an uncertified assumption);
%   - Thm. 1, CORRECTED: e1_i = ||Cb_i|| sup_{x0 in X0} ||xb_0||, xb_0 = (H x0, S H x0),
%     Cb = (C H^(-1), -C_r). The printed statement has ||Cb_i||^2 (lambda_max(Cb_i' Cb_i))
%     in place of ||Cb_i||; its proof bounds the square of the error by that product, and
%     Table 4 uses the square root (literature errata). The proof uses that the balanced
%     realization is contractive (A~ + A~' <= 0), checked numerically; sup ||xb_0|| is
%     bounded componentwise, as in Sec. 3.4.
%   With X0 = {0} (the default when T declares no initial set) e1 = 0 and no full
%   balancing is needed; otherwise the Gramians must be nonsingular (numerically).
%   X0, U: ddma.box, {lo, hi} or [] for the defaults of ddma.peak_error_bound. Python
%   ddma.reduction.tran2017_bound.
if nargin < 2, X0 = []; end
if nargin < 3, U = []; end
if nargin < 4 || isempty(constant), constant = 'lam1992'; end
if ~bt.continuous
    error('ddma:tran2017_bound', 'tran2017 is the continuous-time bound; use ''exact_sum''');
end
[X0, U] = ddma.internal.bt_boxes(bt, X0, U);
n = bt.concrete.n_x; k = bt.order;
s = bt.hsv;
j = (k + 1:n)';
unorm = norm(max(abs(U.lo), abs(U.hi)));
switch constant
    case 'lam1992', w = 4 * j - 3;
    case 'tran2017', w = 2 * j - 1;
    otherwise
        error('ddma:tran2017_bound', 'constant must be ''lam1992'' or ''tran2017''');
end
e2 = 2 * sum(w .* s(k + 1:end)) * unorm;
p = size(bt.concrete.C, 1);
if all(X0.lo == 0) && all(X0.hi == 0)
    e1 = zeros(1, p);
else
    e1 = thm1(bt, X0);
end
loc = 'Thm. 1 (corrected: square root), Thm. 3, eq. (4)';
srcs = {ddma.citation('tran2017order', loc)};
if strcmp(constant, 'lam1992')
    srcs{end + 1} = ddma.citation('lam1992l1', 'Cor. 3.1, Rem. 3.2');
    asm = {};
    cnote = 'Lam and Anderson 1992, Cor. 3.1';
else
    asm = {ddma.assumption('l1_impulse_bound', 'statement', ['the impulse-response bound ' ...
        '||g - g_r||_1 <= 2 sum_{j>k} (2j - 1) sigma_j behind Thm. 3, quoted by Tran et al. ' ...
        'from Obinata and Anderson; not read by ddma (Lam and Anderson 1992 prove only the ' ...
        'larger 2 sum (4j - 3) sigma_j)'], ...
        'certified', false, 'source', ddma.citation('tran2017order', 'Thm. 3 and its proof'))};
    cnote = 'Tran Thm. 3';
end
b = struct('type', 'peak_error_bound', 'epsilon', e1 + e2, 'initial_part', e1, ...
    'input_part', repmat(e2, 1, p), 'method', 'tran2017', 'X0', X0, 'U', U, 'steps', 0, ...
    'tail', [], 'sources', {srcs}, 'results', {{}}, ...
    'note', ['Tran et al. 2017 Thm. 3 (input part) and Thm. 1 with the square root its ' ...
    'proof gives (the printed statement lacks it; literature errata); L1 constant: ' cnote], ...
    'assumptions', {asm});
b.truncation = struct('order', bt.order, 'W', bt.W);
end

function e1 = thm1(bt, X0)
F = bt.full; k = bt.order; s = F.s;
if ~(s(end) > s(1) * 1e-12)
    error('ddma:tran2017_bound', ['the Gramians are numerically singular: Tran et al. ' ...
        'Thm. 1 needs the full balancing transformation; use X0 = {0} or a discrete-time ' ...
        'model with ''exact_sum''']);
end
root = s' .^ -0.5;
H = bsxfun(@times, F.Lo * F.Uo, root)';      % x~ = H x
Hinv = bsxfun(@times, F.Lc * F.Zo, root);
At = H * bt.concrete.A * Hinv;
mu = max(eig(At + At'));
if mu > 1e-8 * max(1, max(abs(At(:))))
    error('ddma:tran2017_bound', ['the balanced realization is not contractive ' ...
        'numerically (A~ + A~'' has a positive eigenvalue %.3g); Tran et al. Thm. 1 does ' ...
        'not apply'], mu);
end
M = [H; H(1:k, :)];
cx = (X0.lo + X0.hi)' / 2; rx = (X0.hi - X0.lo)' / 2;
sup = abs(M * cx) + abs(M) * rx;
Cb = [bt.concrete.C * Hinv, -bt.reduced.C];
e1 = sqrt(sum(Cb .^ 2, 2))' * norm(sup);
end
