function chi = growth_bound(theta, s, w_bar, tau)
%GROWTH_BOUND The growth bound chi(s) = Theta (s + w_bar tau) of Ajeleye et al. 2023, Eq. (6).
%   chi = ddma.growth_bound(theta, s, w_bar, tau) with s and w_bar of length n; returns a
%   row. Same as the Python ddma.growth_bound.growth_bound.
chi = (theta * (s(:) + w_bar(:) * tau))';
end
