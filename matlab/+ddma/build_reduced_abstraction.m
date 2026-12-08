function A = build_reduced_abstraction(model, Xr, cells, inputs)
%BUILD_REDUCED_ABSTRACTION Grid abstraction of a reduced linear model.
%   A = ddma.build_reduced_abstraction(model, Xr, cells, inputs) for model =
%   ddma.balanced_reduction(...): a uniform grid of cells(j) cells per axis on the box Xr
%   (ddma.box or {lo, hi}) and the input points inputs (p x m); box images from the
%   bounded-derivative cones (thesis Sec. 3.1.2, ddma.build_jacobian_bound_abstraction with
%   2 points per axis) with the reduced model's exact Jacobian, which are the exact box
%   hulls. "The reduced state lies in the cell" is a feedback refinement relation (Reissig
%   et al. 2017, Def. V.2). Python ddma.reduced_control.build_reduced_abstraction.
s = model.system;
if iscell(Xr), lo = Xr{1}; hi = Xr{2}; else, lo = Xr.lo; hi = Xr.hi; end
edges = ddma.uniform_partition(lo, hi, cells);
A = ddma.internal.rc_linear_abstraction(s.A, s.B, s.c, 0, 0, edges, inputs, ...
    'exact Jacobian of the reduced linear model');
end
