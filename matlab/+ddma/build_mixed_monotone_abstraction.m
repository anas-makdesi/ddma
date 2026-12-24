function A = build_mixed_monotone_abstraction(d, Xedges, inputs, W, varargin)
%BUILD_MIXED_MONOTONE_ABSTRACTION Interval abstraction of Coogan and Arcak (HSCC 2015), Thm. 2.
%   A = ddma.build_mixed_monotone_abstraction(d, Xedges, inputs, W, 'assume_invariant', false,
%   'origin', '', 'certified', true, 'source', c) on the rectangular grid Xedges (any edges; its box is the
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
%   refinement from the concrete system to A). source: where d comes from, a ddma.citation
%   (default Defs. 2-3; for ddma.sign_stable_decomposition pass
%   ddma.citation('coogan2015efficient', 'Prop. 1, eqs. (9)-(11) (sign-stable Jacobians)'),
%   as Python records). Also time, domain, method_name and
%   method_parameters for the record view ddma.as_abstraction(A, sys). Same as the Python
%   ddma.mixed_monotone.build_mixed_monotone_abstraction (cells there in C order).
o = ddma.internal.name_values(struct('assume_invariant', false, 'origin', '', ...
    'certified', true, 'source', []), varargin);
if isempty(o.source)
    o.source = ddma.citation('coogan2015efficient', 'Defs. 2-3 (decomposition function)');
end
if isempty(W), L = 1; else, L = numel(W); end
lo_g = cellfun(@(e) e(1), Xedges(:))';
hi_g = cellfun(@(e) e(end), Xedges(:))';
A = ddma.internal.box_abstraction(@(clo, chi, u) ddma.mixed_monotone_box(d, clo, chi, W, u), ...
    Xedges, inputs, L, lo_g, hi_g, o.assume_invariant, 'ddma:build_mixed_monotone_abstraction', 1e-12);
stmt = ['d(x, w, x, w, u) = F(x, u, w); d nondecreasing in (x, w) and nonincreasing in ' ...
        '(x_hat, w_hat) for the componentwise order, on X x W, for every input point ' ...
        '(Def. 2, C1-C3)'];
if ~isempty(o.origin), stmt = [stmt '; d from: ' o.origin]; end
if o.assume_invariant
    stmt = [stmt '; and every successor of a state of X lies in X (F maps X into X, given by ' ...
            'the caller)'];
end
A.method_name = 'ddma.mixed_monotone';
A.method_parameters = struct('cells', A.shapeX, 'n_inputs', A.shapeU, 'how', sprintf( ...
    ['box images from two evaluations of a decomposition function (Thm. 1), ' ...
     '%d disturbance box(es)'], L));
asm = ddma.assumption('decomposition_function', 'statement', stmt, 'origin', 'given', ...
    'certified', o.certified, 'source', o.source);
src = {ddma.citation('coogan2015efficient', 'Thm. 1, eq. (27) (box image from two evaluations)'), ...
       ddma.citation('coogan2015efficient', 'Thm. 2, eqs. (33)-(34); Algorithms 1 and 3'), ...
       ddma.citation('reissig2017feedback', 'Def. V.2 (feedback refinement relation)'), asm.source};
A.guarantee = ddma.guarantee(ddma.claim('relation_holds', 'relation', 'feedback_refinement', 'left', 'concrete'), ...
    'assumptions', {asm}, 'sources', src, 'note', ...
    ['Thm. 2 gives the transition condition (33) for the cells; with each state related to ' ...
     'the one cell that locates it, (33) is the feedback refinement condition of Def. V.2 ' ...
     'of reissig2017feedback [elementary]; pairs whose image leaves X are disabled ' ...
     '(Prop. VII.1) [elementary], or X is invariant by assumption.']);
end
