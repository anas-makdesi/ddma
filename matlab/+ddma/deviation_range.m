function r = deviation_range(lo, hi)
%DEVIATION_RANGE Precision value: H_c(x_c) - H_a(x_a) lies in [lo, hi] (concrete minus
%   abstract, per output; bounds may be infinite on one side, each interval non-empty).
%   Python ddma.core.ErrorRange (renamed here: ddma.error_range is kept free for
%   reduction.error_range). Covers the ordered condition H_c <= H_a + eps of Saoud et al.
%   2026, Def. 3 (lo = -Inf) and the per-step error range of R-0036 (EB_N).
lo = double(lo(:)'); hi = double(hi(:)');
if numel(lo) ~= numel(hi) || isempty(lo)
    error('ddma:precision', 'lo and hi must have one non-empty size');
end
if any(isnan([lo hi])) || any(lo > hi) || any(lo == Inf) || any(hi == -Inf)
    error('ddma:precision', 'each interval [lo_i, hi_i] must be non-empty with finite inner ends');
end
r = struct('type', 'error_range', 'lo', lo, 'hi', hi);
end
