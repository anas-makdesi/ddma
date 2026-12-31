function A = build_symbolic_abstraction(step, Xedges, inputs, growth, w_center, assumption)
%BUILD_SYMBOLIC_ABSTRACTION Grid abstraction from a growth bound (Reissig et al., TAC 2017).
%   A = ddma.build_symbolic_abstraction(step, Xedges, inputs, growth, w_center, assumption)
%   builds the abstraction of Def. VIII.3 of Reissig, Weber and Rungger (TAC 2017) on a
%   uniform grid. step(x, u, w): the unperturbed sampled successor phi(tau, x, u) for x
%   (m x n), u (m x nu), w (m x nw; called with w_center, default zeros(1, n)). Xedges: uniform
%   state partition (its box is the state box X). inputs: the input points (p x nu) or a
%   ddma.point_partition. growth(r, u): a growth bound (Def. VIII.2), row of length n, e.g.
%   @(r, u) ddma.lipschitz_growth_bound(L, tau, w_bar, r, u). assumption: what the growth
%   bound rests on (ddma.assumption; default an uncertified 'growth_bound' assumption).
%   The successor box of a cell is the successor of its centre plus or minus growth(half
%   widths, u); its successor cells are the closed cells it meets (eq. (24)); a pair whose
%   box leaves X is disabled (removing inputs keeps a feedback refinement, Def. V.2 and
%   Prop. VII.1 [elementary]; overflow cells stay implicit, as in SCOTS). step must add w
%   to the vector field (eq. (22)) and be exact up to what the growth bound absorbs. A has the fields that
%   ddma.safety and ddma.reach_avoid read (Xedges, Uedges = {}, Upoints, shapeX, shapeU,
%   first, last (0-based, nQ x nP x n, int32), enabled, lazy = false; cells in column-major
%   order), plus radius (nP x n), center_succ (nQ x nP x n), n_transitions and guarantee
%   (feedback refinement from the sampled system to A, Thm. VIII.4), and time, domain (the
%   enabling box), method_name, method_parameters for the record view
%   ddma.as_abstraction(A, sys). Same as the Python
%   ddma.symbolic.build_abstraction (cells there are numbered in C order).
if isstruct(inputs) && isfield(inputs, 'type') && strcmp(inputs.type, 'finite_point_partition')
    U = inputs;
else
    U = ddma.point_partition(inputs);
end
n = numel(Xedges);
if nargin < 5 || isempty(w_center), w_center = zeros(1, n); end
if nargin < 6 || isempty(assumption)
    assumption = ddma.assumption('growth_bound', 'statement', ...
        ['growth(r, u) bounds |xi(x, u, w) - phi(tau, c, u)| componentwise for ' ...
         '|x - c| <= r and every disturbance (Def. VIII.2)'], 'certified', false);
end
widths = zeros(1, n);
for j = 1:n
    dj = diff(Xedges{j});
    if any(abs(dj - dj(1)) > 1e-9 * max(abs(dj(1)), 1))
        error('ddma:build_symbolic_abstraction', 'Xedges must be a uniform partition');
    end
    widths(j) = dj(1);
end
shX = ddma.grid_shape(Xedges);
nQ = prod(shX); nP = U.n_cells;
lo_g = cellfun(@(e) e(1), Xedges(:))';
hi_g = cellfun(@(e) e(end), Xedges(:))';
r = widths / 2 * (1 + 1e-9);
radius = zeros(nP, n);
for p = 1:nP
    radius(p, :) = reshape(growth(r, U.points(p, :)), 1, n);
end
if any(~isfinite(radius(:))) || any(radius(:) < 0)
    error('ddma:build_symbolic_abstraction', 'growth must return n finite nonnegative radii');
end
subs = ddma.all_subs(shX);
centres = lo_g + (subs + 0.5) .* widths;
first = zeros(nQ, nP, n, 'int32'); last = first;
enabled = false(nQ, nP);
succ = zeros(nQ, nP, n);
tol = 1e-9 * widths;
for p = 1:nP
    c = step(centres, repmat(U.points(p, :), nQ, 1), repmat(w_center(:)', nQ, 1));
    succ(:, p, :) = reshape(c, [nQ, 1, n]);
    blo = c - radius(p, :); bhi = c + radius(p, :);
    enabled(:, p) = all(blo >= lo_g, 2) & all(bhi <= hi_g, 2);
    f = min(max(ceil((blo - lo_g - tol) ./ widths - 1), 0), shX - 1);
    g = min(max(floor((bhi - lo_g + tol) ./ widths), 0), shX - 1);
    for j = 1:n  % the rounding of a width adds up along the axis: compare with the edges (F-857)
        e = Xedges{j}(:); k = shX(j);
        while true  % usually one round without a change
            before = f(:, j) > 0 & e(max(f(:, j), 0) + 1) >= blo(:, j) - tol(j);
            behind = g(:, j) < k - 1 & e(min(g(:, j) + 2, k + 1)) <= bhi(:, j) + tol(j);
            if ~any(before | behind), break; end
            f(before, j) = f(before, j) - 1;
            g(behind, j) = g(behind, j) + 1;
        end
    end
    first(:, p, :) = reshape(int32(f), [nQ, 1, n]);
    last(:, p, :) = reshape(int32(g), [nQ, 1, n]);
end
A = struct('Xedges', {Xedges}, 'Uedges', {{}}, 'Upoints', U.points, 'shapeX', shX, ...
           'shapeU', nP, 'first', first, 'last', last, 'enabled', enabled, 'lazy', false);
A.radius = radius; A.center_succ = succ;
A.time = ddma.discrete_time();
A.domain = ddma.box(lo_g, hi_g);
A.method_name = 'ddma.symbolic';
A.method_parameters = struct('cells', shX, 'n_inputs', nP, 'how', ...
    'growth bound given by the caller');
cnt = prod(double(last - first + 1), 3);
A.n_transitions = sum(cnt(enabled));
src = {ddma.citation('reissig2017feedback', 'Defs. VIII.2, VIII.3, Thm. VIII.4')};
if isfield(assumption, 'source') && ~isempty(assumption.source)
    src{end + 1} = assumption.source;
end
A.guarantee = ddma.guarantee(ddma.claim('relation_holds', 'relation', 'feedback_refinement', 'left', 'concrete'), ...
    'assumptions', {assumption}, 'sources', src, 'note', ...
    ['Each state is related to the one cell that locates it (a sub-relation of x in the ' ...
     'closed cell, still a feedback refinement [elementary]); states outside the grid map ' ...
     'to no cell; pairs whose box leaves X are disabled, which keeps a feedback refinement ' ...
     '(Def. V.2, Prop. VII.1) [elementary].']);
end
