function A = build_oracle_abstraction(oracle, Xedges, inputs, varargin)
%BUILD_ORACLE_ABSTRACTION Grid abstraction from a successor oracle (interval reachability).
%   A = ddma.build_oracle_abstraction(oracle, Xedges, inputs, 'X', [], 'assume_invariant',
%   false, 'method_name', 'ddma.oracles'): for each cell of the grid Xedges and each input
%   point (rows of inputs; [] for none), the successors are the closed cells that meet
%   oracle.box_image(cell, u); a pair whose box leaves the state box X ({lo, hi}; default
%   the grid's box) is disabled (the "Out" state of Meyer et al. book 2021 Sec. 10.1, eq.
%   (10.2)); X must lie in the grid's box. assume_invariant: the caller knows F maps X into
%   X (no pair disabled; recorded in the assumption). "x lies in the cell" is a feedback refinement relation from the concrete
%   system to A (Reissig et al. 2017 Def. V.2, Prop. VII.1 for disabled pairs
%   [elementary]). oracle: a struct of ddma.monotone_reachability,
%   ddma.mixed_monotone_reachability, ddma.sampled_data_mixed_monotone or
%   ddma.growth_bound_reachability (or any struct with box_image, assumption, name,
%   sources, and margin: the relative margin against rounding by which box_image widened its
%   boxes, 0 without the field). A has the fields of ddma.build_mixed_monotone_abstraction (usable by
%   ddma.safety, ddma.reach_avoid and ddma.as_abstraction). Same as the Python
%   ddma.oracles.build_oracle_abstraction.
o = ddma.internal.name_values(struct('X', [], 'assume_invariant', false, ...
    'method_name', 'ddma.oracles'), varargin);
lo_g = cellfun(@(e) e(1), Xedges(:))';
hi_g = cellfun(@(e) e(end), Xedges(:))';
if isempty(o.X)
    Xlo = lo_g; Xhi = hi_g;
else
    if isstruct(o.X), Xlo = o.X.lo(:)'; Xhi = o.X.hi(:)'; else, Xlo = o.X{1}(:)'; Xhi = o.X{2}(:)'; end
    tol = 1e-12 * (1 + max(abs([Xlo Xhi])));
    if any(lo_g > Xlo + tol) || any(hi_g < Xhi - tol)
        error('ddma:build_oracle_abstraction', 'the grid''s box must contain X');
    end
    if o.assume_invariant && (any(abs(lo_g - Xlo) > tol) || any(abs(hi_g - Xhi) > tol))
        error('ddma:build_oracle_abstraction', ['a grid sticking out of X and ' ...
              'assume_invariant exclude each other']);
    end
end
if isfield(oracle, 'margin'), margin = oracle.margin; else, margin = 0; end
A = ddma.internal.box_abstraction(oracle.box_image, Xedges, inputs, 1, Xlo, Xhi, ...
    o.assume_invariant, 'ddma:build_oracle_abstraction', margin);
src = [oracle.sources, {ddma.citation('meyer2021interval', 'Sec. 10.1, eq. (10.2)'), ...
       ddma.citation('reissig2017feedback', 'Def. V.2 (feedback refinement relation)')}];
if isfield(oracle.assumption, 'source') && ~isempty(oracle.assumption.source)
    src{end + 1} = oracle.assumption.source;
end
how = ['box images from the successor oracle ' oracle.name];
asm = oracle.assumption;
note = ['Each state is related to the one cell that locates it, a sub-relation of ''x in ' ...
    'the closed cell'', still a feedback refinement [elementary]; '];
if o.assume_invariant   % as Python's build_box_abstraction
    asm.statement = [asm.statement '; and every successor of a state of X lies in X ' ...
        '(F maps X into X, given by the caller)'];
    asm.parameters.X_invariant = true;
    note = [note 'X is invariant by assumption, so the part of a box outside X holds no ' ...
        'successor [elementary]'];
else
    note = [note 'pairs whose image leaves X are disabled, which keeps a feedback ' ...
        'refinement (Def. V.2, Prop. VII.1 of reissig2017feedback) [elementary]'];
end
A.guarantee = ddma.guarantee(ddma.claim('relation_holds', 'relation', ...
    'feedback_refinement', 'left', 'concrete'), 'assumptions', {asm}, ...
    'sources', src, 'note', [how '. ' note]);
A.method_name = o.method_name;
A.method_parameters = struct('cells', A.shapeX, 'n_inputs', A.shapeU, 'how', how);
end
