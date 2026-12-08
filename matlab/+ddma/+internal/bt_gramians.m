function [P, Q, Lc, Lo] = bt_gramians(A, B, C, continuous)
%BT_GRAMIANS Controllability and observability Gramians and square factors (internal).
%   Continuous: A P + P A' + B B' = 0, A' Q + Q A + C' C = 0; discrete: A P A' - P + B B' = 0,
%   A' Q A - Q + C' C = 0; both symmetrised. Lc, Lo: square factors P = Lc Lc', Q = Lo Lo'
%   from the eigendecomposition, eigenvalues below zero (rounding) set to zero. Python
%   ddma.reduction._gramians and _factor.
P = ddma.internal.lyap_solve(A, B * B', continuous);
Q = ddma.internal.lyap_solve(A', C' * C, continuous);
P = (P + P') / 2; Q = (Q + Q') / 2;
Lc = factor(P); Lo = factor(Q);
end

function L = factor(G)
[V, w] = eig(G);
w = diag(w);
L = V * diag(sqrt(max(w, 0)));
end
