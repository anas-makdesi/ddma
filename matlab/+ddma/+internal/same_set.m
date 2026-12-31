function tf = same_set(a, b)
%SAME_SET True when two set records have the same type and data fields (internal).
%   In the sets of ddma, function handles (contains, sample, ...) are built from the data and
%   not compared: MATLAB takes two handles created separately as unequal. In a set of any other
%   type the handles must be the same too. Python: ddma.core.geometry.sets.same_set.
if isempty(a) || isempty(b), tf = isempty(a) && isempty(b); return, end
if ~isstruct(a) || ~isstruct(b), tf = isequal(a, b); return, end
tf = isfield(a, 'type') && isfield(b, 'type') && strcmp(a.type, b.type);
if ~tf, return, end
f = fieldnames(a);
if ~isequal(sort(f), sort(fieldnames(b))), tf = false; return, end
built_in = any(strcmp(a.type, {'box', 'finite_set', 'index_set', 'union', 'box_subsets', ...
    'box_image', 'interval_pairs'}));
for k = 1:numel(f)
    v = a.(f{k}); w = b.(f{k});
    if isa(v, 'function_handle') && built_in, continue, end
    if isstruct(v) && isfield(v, 'type')   % a nested set record (e.g. box_subsets.base)
        tf = ddma.internal.same_set(v, w);
    elseif iscell(v) && iscell(w) && isequal(size(v), size(w))   % e.g. the members of a union
        tf = all(cellfun(@(p, q) ddma.internal.same_set(p, q), v(:), w(:)));
    else
        tf = isequal(v, w);
    end
    if ~tf, return, end
end
end
