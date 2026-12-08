function xs = steady_state(T, u, w)
%STEADY_STATE Steady state of a discrete-time linear plant at a constant input.
%   xs = ddma.steady_state(T, u, w): x_s = (I - A)^(-1) (B u + E w + c) for T a
%   discrete-time ddma.linear_system, u the input and w the disturbance (default 0); a row.
%   Python ddma.reduced_control.steady_state.
ddma.internal.rc_check_plant(T);
n = size(T.A, 1);
rhs = T.B * double(u(:)) + T.c(:);
if size(T.E, 2)
    if nargin < 3 || isempty(w), w = zeros(size(T.E, 2), 1); end
    rhs = rhs + T.E * double(w(:));
end
IA = eye(n) - T.A;
if rcond(IA) < eps   % Python's np.linalg.solve raises for a singular matrix
    error('ddma:reduced_control', 'I - A is singular: the plant has no unique steady state');
end
xs = (IA \ rhs)';
end
