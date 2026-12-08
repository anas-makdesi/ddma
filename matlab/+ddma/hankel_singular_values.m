function s = hankel_singular_values(T)
%HANKEL_SINGULAR_VALUES Hankel singular values of a stable ddma.linear_system.
%   s = ddma.hankel_singular_values(T): sigma_1 >= ... >= sigma_n (column), the square roots
%   of the eigenvalues of the product of the Gramians (Tran et al. 2017 [tran2017order],
%   Sec. 3.1), computed as the singular values of Lo' Lc with P = Lc Lc', Q = Lo Lo'.
%   Continuous or discrete time (discrete Lyapunov equations). Python
%   ddma.reduction.hankel_singular_values.
ddma.internal.bt_check_plain(T);
ct = strcmp(T.time.type, 'continuous_time');
if ~ddma.internal.bt_stable(T.A, ct)
    error('ddma:balanced_truncation', 'the system is not asymptotically stable');
end
[~, ~, Lc, Lo] = ddma.internal.bt_gramians(T.A, T.B, T.C, ct);
s = svd(Lo' * Lc);
end
