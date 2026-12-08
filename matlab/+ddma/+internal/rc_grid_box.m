function B = rc_grid_box(lo, hi, margin)
%RC_GRID_BOX Box hull of the rows of [lo, hi], enlarged by margin of its width per side
%   (widths at least 1e-9) (internal; Python reduced_control._grid_box).
glo = min(lo, [], 1); ghi = max(hi, [], 1);
w = max(ghi - glo, 1e-9);
B = ddma.box(glo - margin * w, ghi + margin * w);
end
