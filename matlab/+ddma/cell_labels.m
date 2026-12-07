function L = cell_labels(edges, props, names)
%CELL_LABELS Conservative labels of the cells of a grid by named sets (roadmap MS.1).
%   L = ddma.cell_labels(edges, props) labels every cell of the rectangular partition edges
%   (cell array of edge vectors, cells in column-major order as ddma.all_subs) by the sets
%   in the struct props (field name = proposition name, value = a set record: ddma.box,
%   ddma.union_set, ddma.finite_set, or any struct with handles boxes_inside(lo, hi) and
%   boxes_meeting(lo, hi)). L = ddma.cell_labels(edges, props, names) picks and orders the
%   propositions (cell array of names; default: all fields of props, in order).
%   Each proposition a gives two literals, labels of their own:
%     L.inside(q, j)   literal  'a': the closed cell q lies in the set of names{j},
%     L.outside(q, j)  literal '!a': the closed cell q is disjoint from it,
%     L.partly(q, j)   neither: the cell meets the set without lying inside it.
%   L.partly is FOR DISPLAY AND DIAGNOSTICS ONLY: no game, controller or guarantee reads
%   it. With a formula in negation normal form, the literals make every accepted abstract
%   run a guarantee for the concrete runs through the same cells (reissig2017feedback,
%   Sec. IX-A builds its abstract specification this way; elementary lemma on the
%   Specifications page of the docs). For a union, 'inside' asks for one member that
%   contains the whole cell (sound). Same as the Python ddma.core.label_cells (whose cell
%   order is C order).
if nargin < 3, names = fieldnames(props)'; end
if ischar(names), names = {names}; end
names = names(:)';
sub = ddma.all_subs(ddma.grid_shape(edges));
[lo, hi] = ddma.cell_bounds(edges, sub);
n = size(lo, 1);
inside = false(n, numel(names)); outside = inside;
for j = 1:numel(names)
    if ~isfield(props, names{j})
        error('ddma:cell_labels', 'no set for the proposition ''%s''', names{j});
    end
    [in, meet] = box_tests(props.(names{j}), lo, hi);
    inside(:, j) = in; outside(:, j) = ~meet;
end
L = struct('names', {names}, 'inside', inside, 'outside', outside, ...
    'partly', ~inside & ~outside);
end

function [in, meet] = box_tests(A, lo, hi)
if isfield(A, 'boxes_inside') && isfield(A, 'boxes_meeting')
    in = logical(A.boxes_inside(lo, hi)); meet = logical(A.boxes_meeting(lo, hi));
    in = in(:); meet = meet(:);
    return
end
if ~isfield(A, 'type'), error('ddma:cell_labels', 'cannot label cells by this set'); end
if isfield(A, 'dim') && A.dim ~= size(lo, 2)
    error('ddma:cell_labels', 'cells have dimension %d, the set has dimension %d', size(lo, 2), A.dim);
end
switch A.type
    case 'box'
        in = all(bsxfun(@ge, lo, A.lo) & bsxfun(@le, hi, A.hi), 2);
        meet = all(bsxfun(@ge, hi, A.lo) & bsxfun(@le, lo, A.hi), 2);
    case 'union'
        in = false(size(lo, 1), 1); meet = in;
        for k = 1:numel(A.members)
            [i, m] = box_tests(A.members{k}, lo, hi);
            in = in | i; meet = meet | m;
        end
    case 'finite_set'
        meet = false(size(lo, 1), 1);
        for k = 1:size(A.points, 1)
            p = A.points(k, :);
            meet = meet | all(bsxfun(@le, lo, p) & bsxfun(@ge, hi, p), 2);
        end
        in = all(lo == hi, 2) & meet;
    case {'empty', 'empty_set'}
        in = false(size(lo, 1), 1); meet = in;
    otherwise
        error('ddma:cell_labels', 'cannot label cells by a set of type ''%s''', A.type);
end
end
