function S = box_subsets(base)
%BOX_SUBSETS The boxes contained in a set base: an output space whose elements are sets.
%   S = ddma.box_subsets(base) with base a ddma.box (or [] for any box): the output space of
%   a system whose outputs are boxes of another system's outputs, as the interval embedding
%   system of Makdesi et al. (IFAC 2026), Sec. 4.1 (Y' = 2^X, restricted to boxes). Handle
%   contains(B): true when the box B (a ddma.box or a {lo, hi} pair) lies in base. Python
%   ddma.core.BoxSubsets.
if nargin < 1, base = []; end
S = struct('type', 'box_subsets', 'base', base);
S.contains = @(B) subset_contains(base, B);
end

function tf = subset_contains(base, B)
if iscell(B), lo = B{1}(:)'; hi = B{2}(:)'; else, lo = B.lo(:)'; hi = B.hi(:)'; end
if any(lo > hi), tf = false; return, end
if isempty(base), tf = true; return, end
if ~isstruct(base) || ~isfield(base, 'lo')
    error('ddma:box_subsets', 'contains needs a base with box bounds (lo, hi)');
end
tf = all(lo >= base.lo) && all(hi <= base.hi);
end
