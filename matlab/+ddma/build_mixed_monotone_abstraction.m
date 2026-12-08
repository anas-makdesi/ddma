function A = build_mixed_monotone_abstraction(d, Xedges, inputs, W, varargin)
%BUILD_MIXED_MONOTONE_ABSTRACTION Interval abstraction of Coogan and Arcak (HSCC 2015), Thm. 2.
%   A = ddma.build_mixed_monotone_abstraction(d, Xedges, inputs, W, 'assume_invariant', false,
%   'origin', '', 'certified', true) on the rectangular grid Xedges (any edges; its box is the
%   state box X) for the input points inputs (p x m, the modes; [] for an autonomous system:
%   one input 0) and the disturbance set W (cell array of {wlo, whi} boxes, their union, eq.
%   (32); [] for none). d: decomposition function handle d(x, w, xh, wh, u) (Defs. 2-3, e.g.
%   ddma.sign_stable_decomposition). Each cell's image is bounded by two evaluations of d per
%   disturbance box (Thm. 1, ddma.mixed_monotone_box); its successors are the closed cells
%   meeting a box (eq. (34)). A pair whose image leaves X is disabled (keeps a feedback
%   refinement [elementary]); with 'assume_invariant' (the source's setting: F maps X into
%   X) no pair is disabled and the part outside X holds no successor. A has the fields that
%   ddma.safety and ddma.reach_avoid read (Xedges, Uedges = {}, Upoints, shapeX, shapeU,
%   first, last (0-based, nQ x nP x n, int32; with several disturbance boxes the hull of the
%   parts), enabled, lazy = false; cells in column-major order), plus parts_first, parts_last
%   (nQ x nP x n x L), n_transitions (exact union of the parts) and guarantee (feedback
%   refinement from the concrete system to A). Same as the Python
%   ddma.mixed_monotone.build_mixed_monotone_abstraction (cells there in C order).
o = ddma.internal.name_values(struct('assume_invariant', false, 'origin', '', ...
    'certified', true), varargin);
if isempty(inputs), inputs = 0; end
U = ddma.point_partition(inputs);
n = numel(Xedges);
shX = ddma.grid_shape(Xedges);
nQ = prod(shX); nP = U.n_cells;
lo_g = cellfun(@(e) e(1), Xedges(:))';
hi_g = cellfun(@(e) e(end), Xedges(:))';
subs = ddma.all_subs(shX);
clo = zeros(nQ, n); chi = clo;
for j = 1:n
    e = Xedges{j}(:)';
    clo(:, j) = e(subs(:, j) + 1)'; chi(:, j) = e(subs(:, j) + 2)';
end
if isempty(W), L = 1; else, L = numel(W); end
first = zeros(nQ, nP, n, 'int32'); last = first;
pf = zeros(nQ, nP, n, L, 'int32'); pl = pf;
enabled = false(nQ, nP);
for p = 1:nP
    [ylo, yhi] = ddma.mixed_monotone_box(d, clo, chi, W, repmat(U.points(p, :), nQ, 1));
    ok = true(nQ, 1);
    for l = 1:L
        a = ylo(:, :, l); b = yhi(:, :, l);
        if o.assume_invariant
            a = max(a, lo_g); b = min(b, hi_g);
            if any(a(:) > b(:))
                error('ddma:build_mixed_monotone_abstraction', ['a box image misses X ' ...
                      'although assume_invariant is true: F does not map X into X']);
            end
        else
            ok = ok & all(a >= lo_g - 2e-12 * (1 + abs(lo_g)), 2) & ...
                 all(b <= hi_g + 2e-12 * (1 + abs(hi_g)), 2);
        end
        for j = 1:n
            e = Xedges{j}(:)';
            tol = 1e-9 * min(diff(e));
            f = sum(bsxfun(@lt, e(2:end), a(:, j) - tol), 2);
            g = sum(bsxfun(@le, e(1:end-1), b(:, j) + tol), 2) - 1;
            pf(:, p, j, l) = int32(min(max(f, 0), shX(j) - 1));
            pl(:, p, j, l) = int32(min(max(g, 0), shX(j) - 1));
        end
    end
    enabled(:, p) = ok;
end
first = min(pf, [], 4); last = max(pl, [], 4);
A = struct('Xedges', {Xedges}, 'Uedges', {{}}, 'Upoints', U.points, 'shapeX', shX, ...
           'shapeU', nP, 'first', first, 'last', last, 'enabled', enabled, 'lazy', false);
A.parts_first = pf; A.parts_last = pl;
A.n_transitions = count_union(A, shX);
stmt = ['d(x, w, x, w, u) = F(x, u, w); d nondecreasing in (x, w) and nonincreasing in ' ...
        '(x_hat, w_hat) for the componentwise order, on X x W, for every input point ' ...
        '(Def. 2, C1-C3)'];
if ~isempty(o.origin), stmt = [stmt '; d from: ' o.origin]; end
if o.assume_invariant
    stmt = [stmt '; and every successor of a state of X lies in X (F maps X into X, given by ' ...
            'the caller)'];
end
asm = ddma.assumption('decomposition_function', 'statement', stmt, 'origin', 'given', ...
    'certified', o.certified, 'source', ...
    ddma.citation('coogan2015efficient', 'Defs. 2-3 (decomposition function)'));
src = {ddma.citation('coogan2015efficient', 'Thm. 1, eq. (27) (box image from two evaluations)'), ...
       ddma.citation('coogan2015efficient', 'Thm. 2, eqs. (33)-(34); Algorithms 1 and 3'), ...
       ddma.citation('reissig2017feedback', 'Def. V.2 (feedback refinement relation)'), asm.source};
A.guarantee = ddma.guarantee(ddma.claim('relation_holds', 'relation', 'feedback_refinement'), ...
    'assumptions', {asm}, 'sources', src, 'note', ...
    ['Thm. 2 gives the transition condition (33) for the cells; with each state related to ' ...
     'the one cell that locates it, (33) is the feedback refinement condition of Def. V.2 ' ...
     'of reissig2017feedback [elementary]; pairs whose image leaves X are disabled ' ...
     '(Prop. VII.1) [elementary], or X is invariant by assumption.']);
end

function N = count_union(A, shX)
% exact number of successor cells of the enabled pairs (union of the parts)
N = 0;
[nQ, nP] = size(A.enabled);
L = size(A.parts_first, 4);
mult = [1 cumprod(shX(1:end-1))];
for q = 1:nQ
    for p = 1:nP
        if ~A.enabled(q, p), continue; end
        if L == 1
            N = N + prod(double(squeeze(A.last(q, p, :)) - squeeze(A.first(q, p, :)) + 1));
            continue;
        end
        cells = [];
        for l = 1:L
            f = double(squeeze(A.parts_first(q, p, :, l)))';
            g = double(squeeze(A.parts_last(q, p, :, l)))';
            sub = ddma.all_subs(g - f + 1) + f;
            cells = [cells; sub * mult']; %#ok<AGROW>
        end
        N = N + numel(unique(cells));
    end
end
end
