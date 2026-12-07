function S = union_set(members)
%UNION_SET The finite union of sets of one dimension as a core set record.
%   S = ddma.union_set({A, B, ...}): struct with type 'union', members (cell array of set
%   records, e.g. ddma.box), dim, and the handles contains(x) (one logical per row of x: the
%   point lies in some member) and box_hull() (the smallest box containing the members'
%   hulls). It cannot be sampled. Same as the Python ddma.core.UnionSet (to_dict: type,
%   members).
if ~iscell(members) || isempty(members)
    error('ddma:union_set', 'a union needs a non-empty cell array of members');
end
dims = cellfun(@(m) m.dim, members);
if any(dims ~= dims(1)), error('ddma:union_set', 'all members must have the same dimension'); end
S = struct('type', 'union', 'dim', dims(1));
S.members = members;
S.contains = @(x) union_contains(members, x);
S.box_hull = @() union_hull(members);
end

function tf = union_contains(members, x)
tf = false(size(x, 1), 1);
for k = 1:numel(members)
    tf = tf | members{k}.contains(x);
end
end

function B = union_hull(members)
lo = inf(1, members{1}.dim); hi = -inf(1, members{1}.dim);
for k = 1:numel(members)
    h = members{k}.box_hull();
    lo = min(lo, h.lo); hi = max(hi, h.hi);
end
B = ddma.box(lo, hi);
end
