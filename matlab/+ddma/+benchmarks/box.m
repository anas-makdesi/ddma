function B = box(lo, hi)
%BOX Axis-aligned box [lo, hi]: since roadmap M1.5 an alias of the core set ddma.box.
%   B = ddma.benchmarks.box(lo, hi) returns ddma.box(lo, hi) (fields type, lo, hi, dim and
%   the handles contains, sample, box_hull; bounds may be infinite). Python's
%   ddma.benchmarks.Box is likewise ddma.core.Box.
B = ddma.box(lo, hi);
end
