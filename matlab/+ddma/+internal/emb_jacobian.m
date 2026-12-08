function [J_lo, J_hi] = emb_jacobian(jacobian, z_lo, z_hi, n_x, n_u, n_out)
%EMB_JACOBIAN Interval Jacobian (k x n_out x n_z) over box rows (internal; Python
%   _jacobian_box): constant bounds {J_lo, J_hi} (n_out x n_z), or the natural inclusion of
%   a Jacobian handle J(x, u, w) -> k x n_out x n_z written with ddma.Interval operations.
[k, d] = size(z_lo);
if iscell(jacobian)
    J_lo = repmat(reshape(jacobian{1}, 1, n_out, d), k, 1, 1);
    J_hi = repmat(reshape(jacobian{2}, 1, n_out, d), k, 1, 1);
    return
end
[x, u, w] = ddma.internal.emb_parts(z_lo, z_hi, n_x, n_u);
J = ddma.Interval(jacobian(x, u, w));
if size(J, 1) ~= k || size(J, 2) ~= n_out || size(J, 3) ~= d || ndims(J) > 3
    error('ddma:inclusion', 'the Jacobian must have size %d x %d x %d, got %s', k, n_out, ...
          d, mat2str(size(J)));
end
J_lo = J.lo; J_hi = J.hi;
end
