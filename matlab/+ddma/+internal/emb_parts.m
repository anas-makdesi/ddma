function [x, u, w] = emb_parts(z_lo, z_hi, n_x, n_u)
%EMB_PARTS The boxes of z = (x, u, w) as ddma.Interval parts (internal; Python _split).
z = ddma.Interval(z_lo, z_hi);
d = size(z_lo, 2);
x = z(:, 1:n_x); u = z(:, n_x + 1:n_x + n_u); w = z(:, n_x + n_u + 1:d);
end
