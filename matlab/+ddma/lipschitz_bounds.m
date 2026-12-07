function L = lipschitz_bounds(L_x, L_w, varargin)
%LIPSCHITZ_BOUNDS Lipschitz constants of a sampled flow in the infinity norm (Ajeleye 2023).
%   L = ddma.lipschitz_bounds(L_x, L_w, 'origin', 'given'|'estimated', 'certified', tf)
%   L_x: |xi(x,u,w) - xi(x',u,w)|_inf <= L_x |x - x'|_inf;
%   L_w: |xi(x,u,w1) - xi(x,u,w2)|_inf <= L_w sup_t |w1(t) - w2(t)|_inf
%   (Ajeleye, Lavaei and Zamani, L-CSS 2023, Eq. (7); the paper assumes them correct,
%   Remark 2). certified defaults to false for estimated constants and true for given ones.
%   L.assumption is the ddma.assumption a guarantee built from them rests on.
%   Same as the Python ddma.growth_bound.LipschitzBounds.
o = ddma.internal.name_values(struct('origin', 'given', 'certified', []), varargin);
if ~any(strcmp(o.origin, {'given', 'estimated'}))
    error('ddma:lipschitz_bounds', 'origin must be ''given'' or ''estimated''');
end
if ~(isscalar(L_x) && isscalar(L_w) && L_x >= 0 && L_w >= 0)
    error('ddma:lipschitz_bounds', 'Lipschitz constants must be non-negative scalars');
end
if isempty(o.certified), o.certified = ~strcmp(o.origin, 'estimated'); end
a = ddma.assumption('flow_lipschitz', 'statement', ...
    '|xi(x,u,w1) - xi(x'',u,w2)|_inf <= L_x |x - x''|_inf + L_w ||w1 - w2||_[0,tau]', ...
    'origin', o.origin, 'parameters', struct('L_x', double(L_x), 'L_w', double(L_w)), ...
    'certified', logical(o.certified), ...
    'source', ddma.citation('ajeleye2023datadriven', 'Eq. (7), Remark 2'));
L = struct('type', 'lipschitz_bounds', 'L_x', double(L_x), 'L_w', double(L_w), ...
           'origin', o.origin, 'certified', logical(o.certified), 'assumption', a);
end
