function [lo, hi] = state_range(A, B, c, X0, U, steps, varargin)
%STATE_RANGE Exact componentwise range of the state of an affine system over a horizon.
%   [lo, hi] = ddma.state_range(A, B, c, X0, U, steps, 'M', I, 'm', 0, 'E', [], 'W', []):
%   the range of z_k, k = 0..steps, of z+ = A z + B u + E w + c from z0 = M x0 + m, x0 in the
%   box X0, inputs in the box U, disturbances in the box W (the sum of absolute coefficients
%   of ddma.reduced_error_range with the identity output; R-0036, Proposition 4). lo, hi:
%   (steps + 1) x n_z. Python ddma.reduced_control.state_range.
o = ddma.internal.name_values(struct('M', [], 'm', [], 'E', [], 'W', []), varargin);
A = double(A); nz = size(A, 1);
B = reshape(double(B), nz, []);
if isempty(c), c = zeros(nz, 1); else, c = double(c(:)); end
if isempty(o.M), Mp = eye(nz); else, Mp = double(o.M); end
if isempty(o.m), mp = zeros(nz, 1); else, mp = double(o.m(:)); end
[x0l, x0h] = ddma.internal.rc_box(X0, size(Mp, 2), 'X0');
[ul, uh] = ddma.internal.rc_box(U, size(B, 2), 'U');
x0c = 0.5 * (x0l + x0h)'; x0r = 0.5 * (x0h - x0l)';
uc = 0.5 * (ul + uh)'; ur = 0.5 * (uh - ul)';
has_w = ~isempty(o.E);
if has_w
    E = double(o.E);
    [wl, wh] = ddma.internal.rc_box(o.W, size(E, 2), 'W');
    wc = 0.5 * (wl + wh)'; wr = 0.5 * (wh - wl)';
end
N = double(steps);
lo = zeros(N + 1, nz); hi = lo;
P = eye(nz); sc = zeros(nz, 1); sr = sc; Pp = [];
for k = 0:N
    if k > 0
        sc = sc + Pp * B * uc + Pp * c;
        sr = sr + abs(Pp * B) * ur;
        if has_w
            sc = sc + Pp * E * wc;
            sr = sr + abs(Pp * E) * wr;
        end
    end
    G = P * Mp;
    centre = G * x0c + P * mp + sc;
    rad = abs(G) * x0r + sr;
    lo(k + 1, :) = (centre - rad)'; hi(k + 1, :) = (centre + rad)';
    Pp = P;
    P = A * P;
end
end
