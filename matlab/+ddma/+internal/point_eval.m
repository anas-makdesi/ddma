function y = point_eval(f, T, x, u, w)
%POINT_EVAL f(x, u, w) on rows, with w = 0 when omitted and one row of u, w broadcast (internal).
k = size(x, 1);
if nargin < 5 || isempty(w), w = zeros(k, T.n_w); end
if size(u, 1) == 1 && k > 1, u = repmat(u, k, 1); end
if size(w, 1) == 1 && k > 1, w = repmat(w, k, 1); end
if size(x, 2) ~= T.n_x || size(u, 2) ~= T.n_u || size(w, 2) ~= T.n_w
    error('ddma:system', 'x, u, w must have %d, %d, %d columns', T.n_x, T.n_u, T.n_w);
end
y = f(x, u, w);
if ~isequal(size(y), [k, T.n_x])
    error('ddma:system', 'the dynamics returned size %s, expected %d x %d', ...
          mat2str(size(y)), k, T.n_x);
end
end
