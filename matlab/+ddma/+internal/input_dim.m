function nu = input_dim(A)
%INPUT_DIM Number of input coordinates of an abstraction (grid or finite input set).
if isfield(A, 'Upoints') && ~isempty(A.Upoints)
    nu = size(A.Upoints, 2);
else
    nu = numel(A.Uedges);
end
end
