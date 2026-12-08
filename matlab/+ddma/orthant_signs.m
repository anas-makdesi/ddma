function [eps_, delta, ok] = orthant_signs(x_signs, w_signs, continuous)
%ORTHANT_SIGNS Orthants for which a sign pattern is monotone (interval reachability).
%   [eps, delta, ok] = ddma.orthant_signs(x_signs, w_signs, continuous): 0/1 row vectors
%   with (-1)^(eps_i + eps_j) s^x_ij >= 0 and (-1)^(eps_i + delta_k) s^w_ik >= 0 (book Meyer
%   et al. 2021 Assumptions 3.1, 3.2; TIRA Assumption 12); ok = false (and eps, delta
%   empty) when none exist. x_signs (n x n), w_signs (n x n_w, [] for none): +1, -1 or 0 per
%   partial derivative, constant on the domain. continuous (default false): the diagonal is
%   ignored (Assumption 3.2); otherwise every diagonal sign must be nonnegative (Assumption
%   3.1). The parity equations eps_i xor eps_j = [s_ij < 0] are solved by propagating
%   parities over the sign graph [elementary]. Same as the Python
%   ddma.interval_reachability.orthant_signs (None there when ok is false).
if nargin < 2 || isempty(w_signs), w_signs = zeros(size(x_signs, 1), 0); end
if nargin < 3, continuous = false; end
n = size(x_signs, 1);
w_signs = reshape(w_signs, n, []); n_w = size(w_signs, 2);
eps_ = []; delta = []; ok = false;
if ~continuous && any(diag(x_signs) < 0), return, end
m = n + n_w;
E = zeros(m); P = zeros(m);   % E(a, b): edge; P(a, b): parity
for i = 1:n
    for j = 1:n
        if i ~= j && x_signs(i, j) ~= 0
            E(i, j) = 1; E(j, i) = 1; P(i, j) = x_signs(i, j) < 0; P(j, i) = P(i, j);
        end
    end
    for k = 1:n_w
        if w_signs(i, k) ~= 0
            E(i, n + k) = 1; E(n + k, i) = 1;
            P(i, n + k) = w_signs(i, k) < 0; P(n + k, i) = P(i, n + k);
        end
    end
end
val = -ones(1, m);
for s = 1:m
    if val(s) >= 0, continue, end
    val(s) = 0; stack = s;
    while ~isempty(stack)
        a = stack(end); stack(end) = [];
        for b = find(E(a, :))
            want = xor(val(a), P(a, b));
            if val(b) < 0
                val(b) = want; stack(end + 1) = b; %#ok<AGROW>
            elseif val(b) ~= want
                return
            end
        end
    end
end
eps_ = val(1:n); delta = val(n + 1:end); ok = true;
end
