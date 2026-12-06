function [ok, F, L] = pair_boxes(A, S, q, p)
%PAIR_BOXES Successor boxes of state-input pairs (q(k), p(k)) (1-based column vectors):
%   ok(k) whether the pair is enabled, F/L (k x nx, 0-based) the first/last successor
%   cells. Shared by the eager abstraction (all pairs) and the lazy one (on demand).
Xedges = A.Xedges; Uedges = A.Uedges;
nx = numel(Xedges);
g_bounds = A.opts.g_bounds; features = A.opts.features; assumption = A.opts.assumption;
k = numel(q);
qs = ddma.all_subs_of(A.shapeX, q); ps = ddma.all_subs_of(A.shapeU, p);
[xlo, xhi] = ddma.cell_bounds(Xedges, qs);
[ulo, uhi] = ddma.cell_bounds(Uedges, ps);
if isstruct(S) && isfield(S, 'successor_box')
    % model contract (M1.2): the model gives the successor boxes, g included
    [lo, hi] = S.successor_box(xlo, xhi, ulo, uhi);
    if ~isequal(size(lo), [k, nx]) || ~isequal(size(hi), [k, nx])
        error('ddma:abstraction', 'successor_box must return two %d x %d arrays', k, nx);
    end
    [ok, F, L] = clip(A, lo, hi, assumption);
    return
end
if ddma.internal.abs_use_mex(A)
    glo = []; ghi = [];
    if ~isempty(g_bounds), [glo, ghi] = g_bounds(xlo, xhi, ulo, uhi); end
    [ok, F, L] = ddma.internal.abs_mex(A, S, q, p, true, glo, ghi);
    return
end
sub = [qs, ps];
[lo, hi] = ddma.internal.map_bounds_at(S, sub(:, features));
if ~isempty(g_bounds)
    [glo, ghi] = g_bounds(xlo, xhi, ulo, uhi);
    lo = lo + glo; hi = hi + ghi;
end
[ok, F, L] = clip(A, lo, hi, assumption);
end

function [ok, F, L] = clip(A, lo, hi, assumption)
%CLIP Enabled pairs and successor cell ranges of the successor boxes [lo, hi].
Xedges = A.Xedges; nx = numel(Xedges); k = size(lo, 1);
Xlo = cellfun(@(e) e(1), Xedges(:)'); Xhi = cellfun(@(e) e(end), Xedges(:)');
if ~isempty(assumption)
    % NaN bounds stay NaN (max/min would drop them), so the pair is not enabled
    nl = isnan(lo); nh = isnan(hi);
    lo = min(max(lo, assumption(1, :)), assumption(2, :));
    hi = min(max(hi, assumption(1, :)), assumption(2, :));
    lo(nl) = NaN; hi(nh) = NaN;
end
ok = all(lo <= hi, 2) & all(isfinite(lo) & isfinite(hi), 2) & all(lo >= Xlo & hi <= Xhi, 2);
F = zeros(k, nx); L = F;
for j = 1:nx
    e = Xedges{j}; kk = numel(e) - 2;
    F(ok, j) = min(max(ddma.searchsorted(e, lo(ok, j), 'right') - 1, 0), kk);
    L(ok, j) = min(max(ddma.searchsorted(e, hi(ok, j), 'right') - 1, 0), kk);
    if ~isempty(assumption)
        cLo = 0; cHi = A.shapeX(j) - 1;
        if isfinite(assumption(1, j)), cLo = ddma.searchsorted(e, assumption(1, j), 'left'); end
        if isfinite(assumption(2, j)), cHi = ddma.searchsorted(e, assumption(2, j), 'right') - 2; end
        F(ok, j) = min(max(F(ok, j), cLo), cHi);
        L(ok, j) = min(max(L(ok, j), cLo), cHi);
    end
end
end
