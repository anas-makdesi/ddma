function [ulo, uhi] = input_boxes(A, p)
%INPUT_BOXES Boxes [ulo, uhi] (k x nu) of the input cells p (1-based) of an abstraction:
%   the cells of A.Uedges, or the degenerate boxes [u_p, u_p] of a finite input set
%   (ddma.point_partition, roadmap M1.3).
if isfield(A, 'Upoints') && ~isempty(A.Upoints)
    ulo = A.Upoints(p(:), :); uhi = ulo;
else
    [ulo, uhi] = ddma.cell_bounds(A.Uedges, ddma.all_subs_of(A.shapeU, p));
end
end
