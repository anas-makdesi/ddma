function F = linear_feedback_inclusion(f, jacobian, n_x, n_u, n_w, K, x_nom, u_ff, varargin)
%LINEAR_FEEDBACK_INCLUSION Closed-loop inclusion function for u = K (x - x_nom) + u_ff.
%   F = ddma.linear_feedback_inclusion(f, jacobian, n_x, n_u, n_w, K, x_nom, u_ff, 'w_nom',
%   zeros, 'permutation', [], 'variant', 'corrected'), after Harapanahalli, Jafarpour and
%   Coogan (ADHS 2024), eq. (6) and App. B:
%       [f_pi] = ([M_x] + [M_u] K)([x] - x_nom) + [M_w]([w] - w_nom) + f(x_nom, u_ff, w_nom),
%   with [M_x M_u M_w] mixed Jacobian matrices (ddma.mixed_jacobian_matrices) at the centre
%   (x_nom, u_ff, w_nom). K: n_u x n_x. Returns the ddma.inclusion_function of (x, w) (no
%   input) for this nominal point.
%   variant:
%   'corrected' (default; new, reviewed, R-0035): the matrices are taken over the box
%       [x^] x (K([x^] - x_nom) + u_ff) x [w^], [x^], [w^] the smallest boxes containing the
%       argument boxes and the nominal point; then Prop. 7(i) applies to every
%       (x, pi(x), w), on any argument box, also on the faces the continuous-time embedding
%       evaluates.
%   'published': the source's construction, the matrices over [x] x {u_ff} x [w]. Not an
%       inclusion function in general (literature errata; counterexample in the Python
%       tests); kept to reproduce the source's numbers, its assumption is uncertified.
%   Python ddma.embedding.LinearFeedbackInclusion(...).at(x_nom, u_ff, w_nom).
o = ddma.internal.name_values(struct('w_nom', [], 'permutation', [], ...
    'variant', 'corrected'), varargin);
if ~any(strcmp(o.variant, {'corrected', 'published'}))
    error('ddma:linear_feedback_inclusion', 'variant must be ''corrected'' or ''published''');
end
jacobian = ddma.internal.emb_check_jacobian(jacobian);
K = reshape(double(K), n_u, n_x);
x_nom = reshape(double(x_nom), 1, n_x);
u_ff = reshape(double(u_ff), 1, n_u);
if isempty(o.w_nom), w_nom = zeros(1, n_w); else, w_nom = reshape(double(o.w_nom), 1, n_w); end
f_nom = ddma.internal.emb_eval_point(f, [x_nom, u_ff, w_nom], n_x, n_u);
corrected = strcmp(o.variant, 'corrected');
sigma = ddma.internal.emb_permutation(o.permutation, n_x + n_u + n_w);
fn = @(zl, zh) closed_loop(jacobian, n_x, n_u, n_w, K, x_nom, u_ff, w_nom, f_nom, ...
    corrected, sigma, zl, zh);
if corrected
    res = {'R-0035'}; org = 'corrected closed-loop inclusion (new, reviewed, R-0035)';
else
    res = {}; org = 'source''s eq. (6) as published (not an inclusion function in general)';
end
F = ddma.inclusion_function(fn, n_x, 0, n_w, 'name', ['linear_feedback_', o.variant], ...
    'source', ddma.citation('harapanahalli2024immrax', ...
    'eq. (6), App. B (closed-loop inclusion function)'), 'certified', corrected, ...
    'results', res, 'origin', org);
end

function [lo, hi] = closed_loop(jacobian, n_x, n_u, n_w, K, x_nom, u_ff, w_nom, f_nom, ...
                                corrected, sigma, z_lo, z_hi)
k = size(z_lo, 1);
x_lo = z_lo(:, 1:n_x); x_hi = z_hi(:, 1:n_x);
w_lo = z_lo(:, n_x + 1:end); w_hi = z_hi(:, n_x + 1:end);
uk = repmat(u_ff, k, 1);
xn = repmat(x_nom, k, 1); wn = repmat(w_nom, k, 1);
if corrected
    hx_lo = min(x_lo, xn); hx_hi = max(x_hi, xn);
    hw_lo = min(w_lo, wn); hw_hi = max(w_hi, wn);
    du = ddma.Interval(hx_lo - xn, hx_hi - xn) * ddma.Interval(K');   % k x n_u
    u_lo = uk + du.lo; u_hi = uk + du.hi;
else
    hx_lo = x_lo; hx_hi = x_hi; hw_lo = w_lo; hw_hi = w_hi;
    u_lo = uk; u_hi = uk;
end
xi_lo = [hx_lo, u_lo, hw_lo]; xi_hi = [hx_hi, u_hi, hw_hi];
c = [xn, uk, wn];
[M_lo, M_hi] = ddma.internal.emb_mixed(jacobian, xi_lo, xi_hi, c, n_x, n_u, sigma, true);
M = ddma.Interval(M_lo, M_hi);
Mx = M(:, :, 1:n_x);
A = Mx;
for l = 1:n_u   % A = M_x + M_u K, k x n_x x n_x
    A = A + M(:, :, n_x + l) .* reshape(K(l, :), 1, 1, n_x);
end
dx = ddma.Interval(reshape(x_lo - xn, k, 1, n_x), reshape(x_hi - xn, k, 1, n_x));
out = sum(A .* dx, 3);
if n_w
    Mw = M(:, :, n_x + n_u + 1:end);
    dw = ddma.Interval(reshape(w_lo - wn, k, 1, n_w), reshape(w_hi - wn, k, 1, n_w));
    out = out + sum(Mw .* dw, 3);
end
lo = f_nom + out.lo; hi = f_nom + out.hi;
end
