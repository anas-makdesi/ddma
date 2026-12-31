function ok = boxes_inside(lo, hi, X_lo, X_hi, margin)
%BOXES_INSIDE Rows of successor boxes [lo, hi] (k x n) that lie in [X_lo, X_hi] (internal).
%   margin: the relative margin against rounding by which the boxes were widened, 0 for none.
%   The box as computed, before it was widened, must lie in X, so X is widened by the same
%   formula. Same as the Python ddma.core.geometry.sets.boxes_inside.
if margin > 0   % (0 * Inf would be NaN)
    X_lo = X_lo - margin * (1 + abs(X_lo)); X_hi = X_hi + margin * (1 + abs(X_hi));
end
ok = all(bsxfun(@ge, lo, X_lo), 2) & all(bsxfun(@le, hi, X_hi), 2);
end
