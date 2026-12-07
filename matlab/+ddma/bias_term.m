function v = bias_term(L_x, L_w, d, w_bar, kind)
%BIAS_TERM Constant part of the bias of the scenario constraints (Ajeleye 2023), 1 x n.
%   v = ddma.bias_term(L_x, L_w, d, w_bar, kind). d: bound on |x - x_l|_inf between a cell
%   point and the data point of its sub-cell (the sub-cell width eta_hat of the paper).
%   kind = 'paper' (default): 4 (L_x d + L_w ||w_bar||_inf) 1 (Ajeleye, Lavaei and Zamani,
%   L-CSS 2023, Eq. (14), with the norm the Lipschitz constants are stated in).
%   kind = 'corrected': 2 (L_x d + 2 L_w ||w_bar||_inf) 1; the remaining part, 2 d Theta 1,
%   depends on Theta and enters the program itself (ddma.fit_growth_matrix with d > 0).
%   The corrected bias is new, unproven (R-0027; docs/methods/ajeleye2023.md).
%   Same as the Python ddma.growth_bound.bias_term.
if nargin < 5 || isempty(kind), kind = 'paper'; end
lam = max(abs(w_bar(:)));
d = max(d(:));
switch kind
    case 'paper'
        val = 4 * (L_x * d + L_w * lam);
    case 'corrected'
        val = 2 * (L_x * d + 2 * L_w * lam);
    otherwise
        error('ddma:bias_term', 'kind must be ''corrected'' or ''paper''');
end
v = val * ones(1, numel(w_bar));
end
