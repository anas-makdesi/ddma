function S = output_masks(A, C, y_offset, safe, elo, ehi, steps)
%OUTPUT_MASKS Step-indexed safe cells: output interval of each cell inside the shrunk safe box.
%   S = ddma.output_masks(A, C, y_offset, safe, elo, ehi) for a grid abstraction A:
%   (N + 1) x nQ logical, S(k + 1, q) true when the output interval C [c_q] + y_offset of
%   cell q lies in [safe.lo - elo(k + 1, :), safe.hi - ehi(k + 1, :)] (the safe box shrunk by
%   the per-step error range, R-0036). ddma.output_masks(A, C, y_offset, safe, [], [],
%   steps): the safe box itself at each of steps + 1 steps. Cells in column-major order.
%   Python ddma.reduced_control.output_masks.
if nargin < 7, steps = []; end
shX = A.shapeX;
[clo, chi] = ddma.cell_bounds(A.Xedges, ddma.all_subs(shX));
C = double(C);
ctr = 0.5 * (clo + chi); rad = 0.5 * (chi - clo);
oc = bsxfun(@plus, ctr * C', double(y_offset(:)'));
orad = rad * abs(C)';
olo = oc - orad; ohi = oc + orad;
if isempty(elo)
    elo = zeros(double(steps) + 1, size(C, 1)); ehi = elo;
end
if iscell(safe), slo0 = safe{1}(:)'; shi0 = safe{2}(:)'; else, slo0 = safe.lo; shi0 = safe.hi; end
N1 = size(elo, 1);
S = false(N1, size(olo, 1));
for k = 1:N1
    slo = slo0 - elo(k, :); shi = shi0 - ehi(k, :);
    S(k, :) = (all(bsxfun(@ge, olo, slo), 2) & all(bsxfun(@le, ohi, shi), 2))';
end
end
