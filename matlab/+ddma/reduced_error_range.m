function [lo, hi] = reduced_error_range(model, X0, U, W, steps)
%REDUCED_ERROR_RANGE Exact per-step range of the output error between a plant and its reduced model.
%   [lo, hi] = ddma.reduced_error_range(model, X0, U, W, steps) for model =
%   ddma.balanced_reduction(...): the range of y_k - yr_k, k = 0..steps, over every x0 in the
%   box X0 (paired as xr0 = M x0 + m), every input sequence in the box U (shared by plant and
%   model) and every disturbance sequence in the box W (plant only; [] when the plant has
%   none). R-0036, Proposition 4 (new, reviewed): the error is affine in independent
%   box-valued arguments, so its range is the centre value plus or minus the sum of absolute
%   coefficients times the half-widths (the form of Le Guernic and Girard 2010, Props. 1-2,
%   for the error system). lo, hi: (steps + 1) x p, widened by the relative rounding margin
%   1e-9 of the magnitudes of the terms plus 1e-12 (R-0036, Remark 6). Python
%   ddma.reduced_control.error_range.
plant = model.plant; red = model.system;
ddma.internal.rc_check_plant(plant);
[n, mu] = size(plant.B);
[x0l, x0h] = ddma.internal.rc_box(X0, n, 'X0');
[ul, uh] = ddma.internal.rc_box(U, mu, 'U');
nw = size(plant.E, 2);
if nw
    if isempty(W), error('ddma:reduced_control', 'the plant has a disturbance: give the box W'); end
    [wl, wh] = ddma.internal.rc_box(W, nw, 'W');
    wc = 0.5 * (wl + wh)'; wr = 0.5 * (wh - wl)';
end
ROUND = 1e-9;
x0c = 0.5 * (x0l + x0h)'; x0r = 0.5 * (x0h - x0l)';
uc = 0.5 * (ul + uh)'; ur = 0.5 * (uh - ul)';
A = plant.A; B = plant.B; C = plant.C; E = plant.E; c = plant.c(:);
Ar = red.A; Br = red.B; Cr = red.C; cr = red.c(:);
Mp = model.M; mp = model.m(:); yo = model.y_offset(:);
P = C; Pr = Cr;
p = size(C, 1);
N = double(steps);
lo = zeros(N + 1, p); hi = lo;
sum_c = zeros(p, 1); sum_r = sum_c; sum_mag = sum_c;
P_prev = []; Pr_prev = [];
for k = 0:N
    if k > 0   % the terms of step k - 1 (powers A^(k-1), Ar^(k-1))
        Gu = P_prev * B - Pr_prev * Br;
        Gc = P_prev * c - Pr_prev * cr;
        sum_c = sum_c + Gu * uc + Gc;
        sum_r = sum_r + abs(Gu) * ur;
        sum_mag = sum_mag + abs(Gu) * abs(uc) + abs(Gc);
        if nw
            Gw = P_prev * E;
            sum_c = sum_c + Gw * wc;
            sum_r = sum_r + abs(Gw) * wr;
            sum_mag = sum_mag + abs(Gw) * abs(wc);
        end
    end
    G0 = P - Pr * Mp;
    centre = G0 * x0c - Pr * mp + sum_c - yo;
    rad = abs(G0) * x0r + sum_r;
    mag = abs(G0) * abs(x0c) + abs(Pr * mp) + sum_mag + abs(yo);
    pad = ROUND * (mag + rad) + 1e-12;
    lo(k + 1, :) = (centre - rad - pad)'; hi(k + 1, :) = (centre + rad + pad)';
    P_prev = P; Pr_prev = Pr;
    P = P * A; Pr = Pr * Ar;
end
end
