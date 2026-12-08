function tf = bt_stable(A, continuous)
%BT_STABLE Asymptotic stability, numerically (internal): max Re eig < 0 in continuous
%   time, spectral radius < 1 in discrete time (Python ddma.reduction._stable).
ev = eig(A);
if continuous, tf = max(real(ev)) < 0; else, tf = max(abs(ev)) < 1; end
end
