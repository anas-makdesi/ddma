function A = build_growth_bound_abstraction(simulate, Xedges, inputs, w_bar, tau, lipschitz, k, varargin)
%BUILD_GROWTH_BOUND_ABSTRACTION Finite abstraction from data-driven growth bounds (Ajeleye 2023).
%   A = ddma.build_growth_bound_abstraction(simulate, Xedges, inputs, w_bar, tau, lipschitz,
%       k, 'bias', 'corrected'|'paper', 'random', false, 'theta_max', 1e6)
%   builds the abstraction of Alg. 1 of Ajeleye, Lavaei and Zamani (L-CSS 2023) on a given
%   uniform grid, for dx/dt = f(x, u) + w(t), w(t) in [-w_bar, w_bar], f unknown, inputs
%   held constant over the sampling time tau.
%   simulate(x, u): one observed sampled successor xi(x, u, w) (any unknown disturbance
%     signal) for x of size m x n and one input row u; returns m x n.
%   Xedges: uniform state partition (cell array of edges, the grid of eta_x).
%   inputs: the abstract inputs, p x nu (one per row), or a ddma.point_partition.
%   lipschitz: ddma.lipschitz_bounds of the sampled flow.
%   k: sub-cells per axis, so N = k^n samples per cell and input.
%   'random', true: each sample uniform in its sub-cell (rand), else sub-cell centres.
%   'bias': 'corrected' (default; new result R-0027, reviewed: needs no bound on Theta) or 'paper'
%     (Eq. (14); its proof uses Lemma 1 of the paper, which the fitted Theta can violate;
%     kept to reproduce the paper). See docs/methods/ajeleye2023.md.
%   For each cell q and input p, Theta is fitted by ddma.fit_growth_matrix and the
%   successor cells are those met by c +- chi(r), with c the observed successor of the cell
%   centre and r the cell half-widths; a pair whose box leaves the state box is disabled
%   (Reissig, Weber and Rungger, TAC 2017, Sec. VIII; overflow convention of SCOTS).
%   Grid optimisation (paper Eq. (16)) is not part of this function.
%   A has the fields of ddma.abstraction that ddma.safety and ddma.reach_avoid read
%   (Xedges, Uedges = {}, Upoints, shapeX, shapeU, first, last (0-based subscripts,
%   nQ x nP x n, int32), enabled (nQ x nP), lazy = false; cells in column-major order),
%   plus theta (nQ x nP x n x n), reach, center_succ (nQ x nP x n), tau, w_bar, lipschitz,
%   bias, n_samples (= k^n, excluding the centre trajectory), n_transitions, time
%   (ddma.discrete_time(tau)), guarantee (feedback refinement from the sampled system to
%   A), finite_system (struct with handles enabled(q), successors(q, p), 1-based), and
%   domain (the enabling box), method_name, method_parameters for the record view
%   ddma.as_abstraction(A, sys).
%   Same as the Python ddma.growth_bound.build_growth_bound_abstraction (cells there are
%   numbered in C order).
o = ddma.internal.name_values(struct('bias', 'corrected', 'random', false, ...
                                     'theta_max', 1e6), varargin);
if ~any(strcmp(o.bias, {'corrected', 'paper'}))
    error('ddma:build_growth_bound_abstraction', 'bias must be ''corrected'' or ''paper''');
end
if isstruct(inputs) && isfield(inputs, 'type') && strcmp(inputs.type, 'finite_point_partition')
    U = inputs;
else
    U = ddma.point_partition(inputs);
end
n = numel(Xedges);
w_bar = w_bar(:)';
widths = zeros(1, n);
for j = 1:n
    dj = diff(Xedges{j});
    if any(abs(dj - dj(1)) > 1e-9 * max(abs(dj(1)), 1))
        error('ddma:build_growth_bound_abstraction', 'Xedges must be a uniform partition');
    end
    widths(j) = dj(1);
end
r = widths / 2;
w_sub = widths / k;
% bound on |x - x_l|_inf for x in a sub-cell and x_l its data point
if o.random, d = max(w_sub); else, d = max(w_sub / 2); end
% Eq. (14) uses the sub-cell size eta_hat itself, whatever the sample points
if strcmp(o.bias, 'paper'), d_bias = max(w_sub); d_corr = 0; else, d_bias = d; d_corr = d; end
varrho = ddma.bias_term(lipschitz.L_x, lipschitz.L_w, d_bias, w_bar, o.bias);

shX = ddma.grid_shape(Xedges);
nQ = prod(shX); nP = U.n_cells;
theta = zeros(nQ, nP, n, n);
reach = zeros(nQ, nP, n); succ = reach;
first = zeros(nQ, nP, n, 'int32'); last = first;
enabled = false(nQ, nP);
lo_all = cellfun(@(e) e(1), Xedges(:))';
hi_all = cellfun(@(e) e(end), Xedges(:))';
subs = ddma.all_subs(shX);
tol = 1e-9 * widths;   % widen so rounding can only add cells
for q = 1:nQ
    [lo, hi] = ddma.cell_bounds(Xedges, subs(q, :));
    center = (lo + hi) / 2;
    pts = ddma.subcell_points(lo, hi, k, o.random);
    for p = 1:nP
        u = U.points(p, :);
        Xp = simulate(pts, u);
        th = ddma.fit_growth_matrix(pts, Xp, w_bar, tau, varrho, d_corr, o.theta_max);
        c = simulate(center, u);
        rr = ddma.growth_bound(th, r, w_bar, tau);
        theta(q, p, :, :) = reshape(th, [1, 1, n, n]);
        reach(q, p, :) = reshape(rr, [1, 1, n]);
        succ(q, p, :) = reshape(c, [1, 1, n]);
        blo = c - rr; bhi = c + rr;
        if all(blo >= lo_all) && all(bhi <= hi_all)
            enabled(q, p) = true;
            first(q, p, :) = reshape(ddma.locate(Xedges, max(blo - tol, lo_all)), [1, 1, n]);
            last(q, p, :) = reshape(ddma.locate(Xedges, min(bhi + tol, hi_all)), [1, 1, n]);
        end
    end
end
A = struct('Xedges', {Xedges}, 'Uedges', {{}}, 'Upoints', U.points, 'shapeX', shX, ...
           'shapeU', nP, 'first', first, 'last', last, 'enabled', enabled, 'lazy', false);
A.theta = theta; A.reach = reach; A.center_succ = succ;
A.centre_samples = ~o.random;
A.tau = double(tau); A.w_bar = w_bar; A.lipschitz = lipschitz; A.bias = o.bias;
A.n_samples = k ^ n;
cnt = prod(double(last - first + 1), 3);
A.n_transitions = sum(cnt(enabled));
A.time = ddma.discrete_time(double(tau));
A.domain = ddma.box(lo_all, hi_all);
A.method_name = 'ddma.growth_bound';
A.method_parameters = struct('cells', shX, 'n_inputs', nP, 'tau', A.tau, 'w_bar', w_bar, ...
    'bias', o.bias, 'n_samples', A.n_samples, 'centre_samples', A.centre_samples);
A.guarantee = growth_guarantee(A);
A.finite_system = struct('type', 'grid_finite_system', 'time', A.time, ...
    'enabled', @(q) find(enabled(q, :)), ...
    'successors', @(q, p) successors(Xedges, shX, enabled, first, last, q, p));
end

function g = growth_guarantee(A)
% Feedback refinement from the sampled system to A: published as far as the source goes for
% bias 'paper' with sub-cell centres (with the Lemma 1 note), unproven with other sample
% points (not covered by the source); bias 'corrected' rests on the new result R-0027
% (proof reviewed, not published), so its status is 'new_unproven'.
lam = ddma.assumption('disturbance_bounds', 'statement', 'w(t) in [-w_bar, w_bar] for all t', ...
                      'parameters', struct('w_bar', A.w_bar));
claim = ddma.claim('relation_holds', 'relation', 'feedback_refinement', 'left', 'concrete');
as = {A.lipschitz.assumption, lam};
if strcmp(A.bias, 'paper')
    note = ['Thm. 2 of the source rests on Lemma 1 (||Theta|| <= L_x), which the ' ...
            'fitted Theta can violate; see docs/methods/ajeleye2023.md.'];
    status = '';
    if ~A.centre_samples   % not covered by the source; its inequality (3) can fail
        note = [note ' The samples are not the sub-cell centres: the source does not ' ...
                'cover this case, and its growth-bound inequality (3) can fail ' ...
                '(counterexample on that page), so this guarantee is unproven.'];
        status = 'new_unproven';
    end
    g = ddma.guarantee(claim, 'assumptions', as, 'sources', ...
        {ddma.citation('ajeleye2023datadriven', 'Sec. III, Thm. 2, Eqs. (6), (13), (14)'), ...
         ddma.citation('reissig2017feedback', ...
                       'Defs. VIII.2, VIII.3, Thm. VIII.4 (Thm. 1 of the source)')}, ...
        'status', status, 'note', note);
else
    g = ddma.guarantee(claim, 'assumptions', as, 'status', 'new_unproven', ...
        'results', {'R-0027'}, 'note', ...
        ['Bias of ajeleye2023datadriven Eq. (14) replaced by a Theta-dependent bound that ' ...
         'does not need its Lemma 1: new, unproven (R-0027; proof reviewed, not ' ...
         'published). See docs/methods/ajeleye2023.md.']);
end
end

function out = successors(Xedges, shX, enabled, first, last, q, p)
% flat 1-based indices (sorted) of the successor cells of (q, p); empty if p is disabled
out = zeros(1, 0);
if ~enabled(q, p), return, end
n = numel(Xedges);
g = cell(1, n);
for j = 1:n, g{j} = double(first(q, p, j)):double(last(q, p, j)); end
[g{:}] = ndgrid(g{:});
s = cell2mat(cellfun(@(v) v(:), g, 'UniformOutput', false));
out = sort(ddma.flat_index(shX, s))';
end
