function [lo, hi] = rc_box(S, n, name)
%RC_BOX Bounds of a bounded box of dimension n (a ddma.box or {lo, hi}) (internal).
if iscell(S), lo = S{1}; hi = S{2}; else, lo = S.lo; hi = S.hi; end
lo = double(lo(:)'); hi = double(hi(:)');
if numel(lo) ~= n || numel(hi) ~= n
    error('ddma:reduced_control', '%s must have dimension %d', name, n);
end
if ~all(isfinite([lo hi])), error('ddma:reduced_control', '%s must be bounded', name); end
if any(lo > hi), error('ddma:reduced_control', '%s needs lo <= hi', name); end
end
