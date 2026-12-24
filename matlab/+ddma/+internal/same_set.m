function tf = same_set(a, b)
%SAME_SET True when two set records have the same type and data fields (internal).
%   Function-handle fields (contains, sample, ...) are ignored: MATLAB compares separately
%   created anonymous handles as unequal. A set that has nothing but handles is compared by
%   them. Python: ddma.core.sets.same_set.
if isempty(a) || isempty(b), tf = isempty(a) && isempty(b); return, end
if ~isstruct(a) || ~isstruct(b), tf = isequal(a, b); return, end
tf = isfield(a, 'type') && isfield(b, 'type') && strcmp(a.type, b.type);
if ~tf, return, end
f = fieldnames(a);
if ~isequal(sort(f), sort(fieldnames(b))), tf = false; return, end
data = ~cellfun(@(n) isa(a.(n), 'function_handle') || any(strcmp(n, {'type', 'dim'})), f);
if ~any(data), tf = isequal(a, b); return, end
for k = 1:numel(f)
    v = a.(f{k});
    if isa(v, 'function_handle'), continue, end
    if ~isfield(b, f{k}), tf = false; return, end
    if isstruct(v) && isfield(v, 'type')   % a nested set record (e.g. box_subsets.base)
        if ~ddma.internal.same_set(v, b.(f{k})), tf = false; return, end
    elseif ~isequal(v, b.(f{k})), tf = false; return, end
end
end
