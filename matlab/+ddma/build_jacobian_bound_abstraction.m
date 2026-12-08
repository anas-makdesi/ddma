function A = build_jacobian_bound_abstraction(f, A_lo, A_hi, Xedges, inputs, varargin)
%BUILD_JACOBIAN_BOUND_ABSTRACTION Grid abstraction from a known map with bounded Jacobian.
%   A = ddma.build_jacobian_bound_abstraction(f, A_lo, A_hi, Xedges, inputs, 'w_lo', 0,
%   'w_hi', 0, 'points_per_axis', 3, 'X', [], 'origin', '', 'certified', true) for
%   x+ in f(x, u) + [w_lo, w_hi] on the rectangular grid Xedges at the input points inputs
%   (p x m). Each cell's image is bounded by ddma.jacobian_box (thesis Ch. 3, Sec. 3.1.2,
%   growth cones of exact values of f); its successors are the closed cells meeting the
%   box; a pair whose box leaves the state box X is disabled. X: {lo, hi} of the state box
%   when the grid sticks out of it (e.g. a centred grid; the Jacobian bounds must hold on
%   all cells); default: the grid's box. A has the fields that ddma.safety and
%   ddma.reach_avoid read (see ddma.build_mixed_monotone_abstraction) and guarantee
%   (feedback refinement from the concrete system to A). Same as the Python
%   ddma.jacobian_image.build_jacobian_bound_abstraction (final "vertices").
o = ddma.internal.name_values(struct('w_lo', 0, 'w_hi', 0, 'points_per_axis', 3, ...
    'X', [], 'origin', '', 'certified', true), varargin);
lo_g = cellfun(@(e) e(1), Xedges(:))';
hi_g = cellfun(@(e) e(end), Xedges(:))';
if isempty(o.X)
    Xlo = lo_g; Xhi = hi_g;
else
    Xlo = o.X{1}(:)'; Xhi = o.X{2}(:)';
    tol = 1e-12 * (1 + max(abs([Xlo Xhi])));
    if any(lo_g > Xlo + tol) || any(hi_g < Xhi - tol)
        error('ddma:build_jacobian_bound_abstraction', 'the grid''s box must contain X');
    end
end
box = @(clo, chi, u) ddma.jacobian_box(f, A_lo, A_hi, clo, chi, u, 'w_lo', o.w_lo, ...
    'w_hi', o.w_hi, 'points_per_axis', o.points_per_axis);
A = ddma.internal.box_abstraction(box, Xedges, inputs, 1, Xlo, Xhi, false, ...
    'ddma:build_jacobian_bound_abstraction');
stmt = ['x+ in f(x, u) + [w_lo, w_hi] with f known and differentiable, df/dx in ' ...
        '[A_lo, A_hi] entrywise on the cells times the inputs used'];
if ~isempty(o.origin), stmt = [stmt '; bounds from: ' o.origin]; end
asm = ddma.assumption('jacobian_bounds', 'statement', stmt, 'origin', 'given', ...
    'certified', o.certified, 'source', ddma.citation('makdesi2023thesis', ...
    'Def. 8, Prop. 7 (growth cones of a bounded-derivative map)'));
src = {asm.source, ddma.citation('makdesi2023thesis', ...
       'Sec. 3.1.2, Prop. 10, eqs. (3.10)-(3.11) and (3.26)-(3.27)'), ...
       ddma.citation('reissig2017feedback', 'Def. V.2 (feedback refinement relation)')};
A.guarantee = ddma.guarantee(ddma.claim('relation_holds', 'relation', 'feedback_refinement'), ...
    'assumptions', {asm}, 'sources', src, 'note', ...
    ['the values of f at the evaluation points are exact data (noise set {0}), so thesis ' ...
     'Prop. 10 bounds f on each cell; adding W is a Minkowski sum [elementary]; each ' ...
     'state related to the cell that locates it gives the feedback refinement condition ' ...
     'of Def. V.2 of reissig2017feedback [elementary]; pairs whose image leaves X are ' ...
     'disabled (Prop. VII.1) [elementary].']);
end
