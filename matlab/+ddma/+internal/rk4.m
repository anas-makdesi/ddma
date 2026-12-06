function x = rk4(f, x, u, w, tau, substeps)
%RK4 substeps classical Runge-Kutta steps of dx/dt = f(x, u, w), u and w constant (internal).
%   Python: ddma.core.rk4_step.
h = tau / substeps;
for s = 1:substeps
    k1 = f(x, u, w);
    k2 = f(x + 0.5 * h * k1, u, w);
    k3 = f(x + 0.5 * h * k2, u, w);
    k4 = f(x + h * k3, u, w);
    x = x + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4);
end
end
