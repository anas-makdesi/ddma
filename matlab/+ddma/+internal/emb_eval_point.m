function y = emb_eval_point(f, c, n_x, n_u)
%EMB_EVAL_POINT f at the rows c of z = (x, u, w) (internal).
y = double(f(c(:, 1:n_x), c(:, n_x + 1:n_x + n_u), c(:, n_x + n_u + 1:end)));
if size(y, 1) == 1 && size(c, 1) > 1, y = repmat(y, size(c, 1), 1); end
end
