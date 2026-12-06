function B = box(lo, hi)
%BOX Axis-aligned box [lo, hi] as a struct with row vectors lo, hi (bounds may be infinite).
%   Provisional: may change without a deprecation period until roadmap item M1.5.
lo = double(lo(:)'); hi = double(hi(:)');
if numel(lo) ~= numel(hi), error('ddma:benchmarks:box', 'lo and hi differ in length'); end
if any(lo > hi), error('ddma:benchmarks:box', 'empty box: lo > hi'); end
B = struct('lo', lo, 'hi', hi);
end
