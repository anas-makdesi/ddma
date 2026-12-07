function m = label_mask(L, f)
%LABEL_MASK Cells on which a literal or a Boolean formula surely holds (roadmap MS.1).
%   m = ddma.label_mask(L, 'a') is L.inside(:, j) for the proposition a, and
%   ddma.label_mask(L, '!a') is L.outside(:, j). For any Boolean formula f (text or from
%   ddma.ltl_parse), m(q) is true when f holds at every point of cell q by the conservative
%   labels L (ddma.cell_labels): f is put in negation normal form and read as a positive
%   formula over the literals. Same as the Python CellLabels.mask and CellLabels.holds.
if ischar(f), f = ddma.ltl_parse(f); end
if ~ddma.internal.ltl_is_boolean(f)
    error('ddma:label_mask', 'only Boolean formulas label cells');
end
m = holds(ddma.ltl_nnf(f), L);
end

function m = holds(f, L)
n = size(L.inside, 1);
switch f.op
    case 'true', m = true(n, 1);
    case 'false', m = false(n, 1);
    case 'ap', m = L.inside(:, col(L, f.name));
    case 'not', m = L.outside(:, col(L, f.args{1}.name));
    case 'and', m = holds(f.args{1}, L) & holds(f.args{2}, L);
    case 'or', m = holds(f.args{1}, L) | holds(f.args{2}, L);
end
end

function j = col(L, name)
j = find(strcmp(name, L.names), 1);
if isempty(j), error('ddma:label_mask', 'no proposition named ''%s''', name); end
end
