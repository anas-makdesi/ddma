function ps = input_subs(A, p)
%INPUT_SUBS 0-based subscripts (k x nu) of the input cells p (1-based) in the input grid of
%   the map: the subscripts in A.Uedges, or for a finite input set the grid cells that
%   contain the points (A.Usubs, from ddma.abstraction; roadmap M1.3).
if isfield(A, 'Upoints') && ~isempty(A.Upoints)
    ps = A.Usubs(p(:), :);
else
    ps = ddma.all_subs_of(A.shapeU, p);
end
end
