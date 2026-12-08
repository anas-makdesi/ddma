function [M_lo, M_hi] = emb_mixed(jacobian, z_lo, z_hi, c, n_x, n_u, sigma, sorted)
%EMB_MIXED Mixed Jacobian matrices (internal; Python mixed_jacobian_matrices and
%   _mixed_matrices_unchecked): column sigma(i) of the interval Jacobian over the box whose
%   coordinates sigma(1..i) span their intervals and the others sit at the centre c
%   (Harapanahalli et al., ADHS 2024, Prop. 7). sigma: 1-based order; sorted: sort the
%   bounds of each sub-box (the centre may lie outside the box, 'published' variant).
[k, d] = size(z_lo);
if iscell(jacobian)
    n_out = size(jacobian{1}, 1);
    [M_lo, M_hi] = ddma.internal.emb_jacobian(jacobian, z_lo, z_hi, n_x, n_u, n_out);
    return
end
M_lo = []; M_hi = [];
lo_i = c; hi_i = c;
for col = sigma(:)'
    lo_i(:, col) = z_lo(:, col); hi_i(:, col) = z_hi(:, col);
    if sorted
        a = min(lo_i, hi_i); b = max(lo_i, hi_i);
    else
        a = lo_i; b = hi_i;
    end
    [x, u, w] = ddma.internal.emb_parts(a, b, n_x, n_u);
    J = ddma.Interval(jacobian(x, u, w));
    if size(J, 1) ~= k || size(J, 3) ~= d || ndims(J) > 3
        error('ddma:inclusion', 'the Jacobian must have size %d x n_out x %d, got %s', ...
              k, d, mat2str(size(J)));
    end
    if isempty(M_lo)
        M_lo = zeros(size(J)); M_hi = M_lo;
    end
    M_lo(:, :, col) = J.lo(:, :, col);
    M_hi(:, :, col) = J.hi(:, :, col);
end
end
