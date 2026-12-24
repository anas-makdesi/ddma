function A = build_embedding_abstraction(E, Xedges, inputs, varargin)
%BUILD_EMBEDDING_ABSTRACTION Grid abstraction from one step of an embedding system.
%   A = ddma.build_embedding_abstraction(E, Xedges, inputs, 'assume_invariant', false) for
%   E = ddma.embedding_system(...) on the rectangular grid Xedges (its box is the state box
%   X) at the input points inputs (p x n_u; [] for an embedding without inputs): for each
%   cell and input point, the next box of the cell (E.box_image, the inclusion property of
%   Makdesi et al., IFAC 2026, Def. 3); the successors are the closed cells meeting it, and
%   a pair whose box leaves X is disabled. "x lies in the cell" is then a feedback
%   refinement relation from the concrete system to A (Reissig et al. 2017, Def. V.2, as for
%   ddma.build_mixed_monotone_abstraction [elementary]): the route from the continuous
%   embedding to a finite abstraction. The grid's box must lie in E.X (where F is
%   assumed); A.time has the period E.tau when E has one. A has the fields that ddma.safety and
%   ddma.reach_avoid read (see ddma.build_mixed_monotone_abstraction), guarantee, and time,
%   domain, method_name ('ddma.embedding.grid'), method_parameters for the record view
%   ddma.as_abstraction(A, sys). Python ddma.embedding.build_embedding_abstraction (cells
%   there in C order; Python takes a cell count per axis or a RectangularPartition).
o = ddma.internal.name_values(struct('assume_invariant', false), varargin);
if isempty(inputs), inputs = zeros(1, max(E.n_u, 1)); end
Xlo = cellfun(@(e) e(1), Xedges(:))'; Xhi = cellfun(@(e) e(end), Xedges(:))';
if ~isempty(E.X) && (any(Xlo < E.X.lo) || any(Xhi > E.X.hi))
    % the inclusion function is assumed on the embedding's X only
    error('ddma:build_embedding_abstraction', 'the grid''s box must lie in the embedding''s X');
end
A = ddma.internal.box_abstraction(E.box_image, Xedges, inputs, 1, Xlo, Xhi, ...
    o.assume_invariant, 'ddma:build_embedding_abstraction', 1e-12);
if ~isempty(E.tau), A.time = ddma.discrete_time(E.tau); end   % one box image = one step
a = E.inclusion.assumption('X x U x W');
if E.continuous   % the integration assumption joins the inclusion assumption
    a.statement = [a.statement, '; ', E.assumptions{2}.statement];
    a.certified = false;
end
g = E.containment_guarantee;
src = [g.sources, {ddma.citation('makdesi2026embeddings', 'Def. 3 (inclusion property)'), ...
    ddma.citation('reissig2017feedback', 'Def. V.2')}];
how = sprintf(['box images from one step of the embedding system (%s inclusion ' ...
    'function)'], E.inclusion.name);
A.method_name = 'ddma.embedding.grid';
A.method_parameters = struct('cells', A.shapeX, 'n_inputs', A.shapeU, 'how', how);
A.guarantee = ddma.guarantee(ddma.claim('relation_holds', 'relation', ...
    'feedback_refinement', 'left', 'concrete'), 'assumptions', {a}, 'sources', [src, ...
    {a.source}], 'note', ['the next box of a cell contains every successor of its states ' ...
    '(inclusion property); each state related to the cell that locates it gives the ' ...
    'feedback refinement condition of Def. V.2 of reissig2017feedback for the shared ' ...
    'input points [elementary]; pairs whose image leaves X are disabled (Def. V.2, Prop. ' ...
    'VII.1 of reissig2017feedback) [elementary]']);
end
