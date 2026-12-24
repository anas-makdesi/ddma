function A = box_abstraction(boxfn, Xedges, inputs, L, Xlo, Xhi, assume_invariant, errid, margin)
%BOX_ABSTRACTION Grid abstraction from any box image of the cells (internal).
%   The generic part of ddma.build_mixed_monotone_abstraction and
%   ddma.build_jacobian_bound_abstraction (Python: ddma.symbolic.build_box_abstraction).
%   boxfn(clo, chi, u) -> [ylo, yhi] (nQ x n x L): boxes that contain every successor of
%   every state of the cells [clo, chi] under u; Xedges: the grid (its box contains the
%   state box [Xlo, Xhi]); inputs: the input points; a pair is enabled when every box lies
%   in [Xlo, Xhi] and in the grid's box (or always, with assume_invariant: then the part of
%   a box outside X holds no successor). margin: the relative margin against rounding by
%   which boxfn widened its boxes (default 0: none); a box may pass X by this margin only
%   (ddma.internal.boxes_inside). Returns the fields that ddma.safety and ddma.reach_avoid
%   read, plus parts_first, parts_last, n_transitions, time and domain (the enabling box
%   [Xlo, Xhi] within the grid's box); no guarantee.
if nargin < 9, margin = 0; end
if isempty(inputs), inputs = 0; end
U = ddma.point_partition(inputs);
n = numel(Xedges);
shX = ddma.grid_shape(Xedges);
nQ = prod(shX); nP = U.n_cells;
lo_g = Xlo(:)'; hi_g = Xhi(:)';
% where the cells end at X up to rounding of their edges, their end is the border
g_lo = cellfun(@(e) e(1), Xedges(:)'); g_hi = cellfun(@(e) e(end), Xedges(:)');
ends = 1e-12 * (1 + max(abs([lo_g hi_g])));
in_lo = max(lo_g, g_lo); same = abs(g_lo - lo_g) <= ends; in_lo(same) = g_lo(same);
in_hi = min(hi_g, g_hi); same = abs(g_hi - hi_g) <= ends; in_hi(same) = g_hi(same);
subs = ddma.all_subs(shX);
clo = zeros(nQ, n); chi = clo;
for j = 1:n
    e = Xedges{j}(:)';
    clo(:, j) = e(subs(:, j) + 1)'; chi(:, j) = e(subs(:, j) + 2)';
end
first = zeros(nQ, nP, n, 'int32'); last = first;
pf = zeros(nQ, nP, n, L, 'int32'); pl = pf;
enabled = false(nQ, nP);
for p = 1:nP
    [ylo, yhi] = boxfn(clo, chi, repmat(U.points(p, :), nQ, 1));
    if size(ylo, 1) ~= nQ || size(ylo, 2) ~= n || ~isequal(size(ylo), size(yhi))
        error(errid, 'the box image must return two nQ x n (x L) arrays');
    end
    if any(isnan(ylo(:))) || any(isnan(yhi(:))) || any(ylo(:) > yhi(:))
        error(errid, 'the box image returned an empty or undefined box');
    end
    ok = true(nQ, 1);
    for l = 1:L
        a = ylo(:, :, l); b = yhi(:, :, l);
        if assume_invariant
            a = max(a, lo_g); b = min(b, hi_g);
            if any(a(:) > b(:))
                error(errid, ['a box image misses X ' ...
                      'although assume_invariant is true: F does not map X into X']);
            end
        else
            ok = ok & ddma.internal.boxes_inside(a, b, in_lo, in_hi, margin);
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
A.time = ddma.discrete_time();
% the enabling box, within the grid's box (Python _box): [] when it misses the grid
dlo = max(lo_g, cellfun(@(e) e(1), Xedges(:))'); dhi = min(hi_g, cellfun(@(e) e(end), Xedges(:))');
if all(dlo <= dhi), A.domain = ddma.box(dlo, dhi); else, A.domain = []; end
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
