function out = grid_dynamics(A, what, q, p)
%GRID_DYNAMICS Finite dynamics of a grid abstraction (internal; Python GridFiniteSystem).
%   grid_dynamics(A, 'enabled', q): the enabled inputs (1-based) at state cell q (1-based
%   flat, column-major). grid_dynamics(A, 'successors', q, p): flat indices (1-based,
%   sorted) of the successor cells of (q, p), the union of the parts' index boxes when A
%   has parts_first/parts_last; empty when p is not enabled at q. For the grid structs of
%   ddma.build_symbolic_abstraction, ddma.build_growth_bound_abstraction,
%   ddma.build_mixed_monotone_abstraction and ddma.build_jacobian_bound_abstraction.
switch what
    case 'enabled'
        out = find(A.enabled(q, :));
    case 'successors'
        out = zeros(1, 0);
        if ~A.enabled(q, p), return, end
        n = numel(A.shapeX);
        if isfield(A, 'parts_first')
            L = size(A.parts_first, 4);
            F = reshape(double(A.parts_first(q, p, :, :)), n, L);
            G = reshape(double(A.parts_last(q, p, :, :)), n, L);
        else
            F = reshape(double(A.first(q, p, :)), n, 1);
            G = reshape(double(A.last(q, p, :)), n, 1);
        end
        for l = 1:size(F, 2)
            g = cell(1, n);
            for j = 1:n, g{j} = F(j, l):G(j, l); end
            [g{:}] = ndgrid(g{:});
            s = cell2mat(cellfun(@(v) v(:), g, 'UniformOutput', false));
            out = [out, ddma.flat_index(A.shapeX, s)']; %#ok<AGROW>
        end
        out = unique(out);
    otherwise
        error('ddma:grid_dynamics', 'unknown query ''%s''', what);
end
end
