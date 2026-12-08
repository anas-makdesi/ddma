function d = sign_stable_decomposition(F, x_signs, w_signs)
%SIGN_STABLE_DECOMPOSITION Decomposition function of Prop. 1 (Coogan and Arcak, HSCC 2015).
%   d = ddma.sign_stable_decomposition(F, x_signs, w_signs) for x+ = F(x, u, w) (rows x, u,
%   w) whose partial derivatives dF_i/dx_j and dF_i/dw_j keep the signs x_signs (n x n) and
%   w_signs (n x nw; [] without disturbance) on X x W (+1, -1, or 0 for an identically zero
%   entry). Returns the handle d(x, w, xh, wh, u) of eqs. (9)-(11) for the componentwise
%   order: output i evaluates F_i with x_j where the sign is >= 0 and xh_j where it is < 0
%   (likewise w), so one evaluation of d costs n evaluations of F. Same as the Python
%   ddma.mixed_monotone.sign_stable_decomposition (without the record; see
%   ddma.build_mixed_monotone_abstraction for the guarantee).
n = size(x_signs, 1);
if nargin < 3, w_signs = zeros(n, 0); end
if ~all(ismember(x_signs(:), [-1 0 1])) || ~all(ismember(w_signs(:), [-1 0 1]))
    error('ddma:sign_stable_decomposition', 'signs must be -1, 0 or +1');
end
negx = x_signs < 0; negw = w_signs < 0;
d = @(x, w, xh, wh, u) decomp(F, negx, negw, x, w, xh, wh, u);
end

function y = decomp(F, negx, negw, x, w, xh, wh, u)
[k, n] = size(x);
y = zeros(k, n);
for i = 1:n
    z = x; z(:, negx(i, :)) = xh(:, negx(i, :));
    v = w;
    if ~isempty(negw), v(:, negw(i, :)) = wh(:, negw(i, :)); end
    Fi = F(z, u, v);
    y(:, i) = Fi(:, i);
end
end
