function [lo, hi] = emb_affine(f_c, J_lo, J_hi, z_lo, z_hi, c)
%EMB_AFFINE f(c) + [J]([z] - c) for rows (internal; Python _affine_image): an interval
%   matrix (k x n_out x d) times an interval vector (k x d).
k = size(z_lo, 1); d = size(z_lo, 2);
J = ddma.Interval(J_lo, J_hi);
dz = ddma.Interval(reshape(z_lo - c, k, 1, d), reshape(z_hi - c, k, 1, d));
s = sum(J .* dz, 3);
lo = f_c + s.lo; hi = f_c + s.hi;
end
