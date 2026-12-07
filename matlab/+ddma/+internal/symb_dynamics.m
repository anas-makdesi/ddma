function out = symb_dynamics(A, S, what, q, p)
%SYMB_DYNAMICS Finite dynamics of T_symb (internal; Python GridFiniteSystem.enabled/successors).
%   symb_dynamics(A, S, 'enabled', q): enabled input cells at state cell q (1-based flat).
%   symb_dynamics(A, S, 'successors', q, p): flat indices (1-based, sorted) of the successor
%   cells of (q, p); empty when p is not enabled at q.
switch what
    case 'enabled'
        nP = prod(A.shapeU);
        ok = ddma.internal.pair_boxes(A, S, q * ones(nP, 1), (1:nP)');
        out = find(ok(:))';
    case 'successors'
        [ok, F, L] = ddma.internal.pair_boxes(A, S, q, p);
        out = zeros(1, 0);
        if ~ok, return, end
        n = numel(F);
        g = cell(1, n);
        for j = 1:n, g{j} = F(j):L(j); end
        [g{:}] = ndgrid(g{:});
        subs = cell2mat(cellfun(@(v) v(:), g, 'UniformOutput', false));
        out = sort(ddma.flat_index(A.shapeX, subs))';
    otherwise
        error('ddma:symb_dynamics', 'unknown query ''%s''', what);
end
end
