function out = ir_decomposition(F, x, w, xh, wh, u, ax, hx, aw, hw)
%IR_DECOMPOSITION g_i(x, w, xh, wh) = F_i(xi^i, u, pi^i) + alpha^i (x - xh) + beta^i (w - wh)
%   (internal; book Meyer et al. 2021 eqs. (4.2), (4.5), (5.3); TIRA eq. (5)) for rows x
%   (k x n), with per-row points ax, hx (n x n x k) and aw, hw (n x n_w x k) of
%   ddma.decomposition_points: n evaluations of F per row (output i from evaluation i).
[k, n] = size(x);
n_w = size(w, 2);
Z = zeros(k * n, n); Wv = zeros(k * n, n_w);
for i = 1:n
    hi_ = reshape(hx(i, :, :), n, k)';           % k x n: use xh where true
    z = x; z(hi_) = xh(hi_);
    Z(i:n:end, :) = z;
    if n_w
        hw_ = reshape(hw(i, :, :), n_w, k)';
        v = w; v(hw_) = wh(hw_);
        Wv(i:n:end, :) = v;
    end
end
U = kron(u, ones(n, 1));
Y = F(Z, U, Wv);
out = zeros(k, n);
d = x - xh; dw = w - wh;
for i = 1:n
    out(:, i) = Y(i:n:end, i) + sum(reshape(ax(i, :, :), n, k)' .* d, 2);
    if n_w
        out(:, i) = out(:, i) + sum(reshape(aw(i, :, :), n_w, k)' .* dw, 2);
    end
end
end
