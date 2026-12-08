function w = witness(name, varargin)
%WITNESS A representation of the relation R as (concrete, abstract) pairs (roadmap M1.1).
%   ddma.witness('identity')                    R = {(x, x)} (thesis Prop. 15)
%   ddma.witness('cell_membership', edges)      R = {(x, q) : x in X_q} (thesis Thm. 3)
%   ddma.witness('composed', inner, outer)      composition of two functional witnesses
%   ddma.witness('box_membership', n)           R = {(x, [lo, hi]) : lo <= x <= hi}, the
%       concrete state and the embedding states whose box contains it (Makdesi et al.,
%       IFAC 2026, Sec. 4.2); abstract_state(x) is the degenerate box [x, x]
%   Fields: type, name, shape and the partition's box lo, hi (for cell membership), and handles abstract_state (for cell
%   membership the MATLAB flat cell index: 1-based, column-major, as in ddma.abstraction)
%   and contains(x_c, x_a) (true if the pair is in R; false outside the partitioned box).
%   Python ddma.core.Identity, CellMembership, ComposedWitness, BoxMembership.
w = struct('type', 'witness', 'name', name);
switch name
    case 'identity'
        w.abstract_state = @(x) x;
        w.contains = @(xc, xa) isequal(xc, xa);
    case 'cell_membership'
        edges = varargin{1};
        w.shape = ddma.grid_shape(edges);
        w.lo = cellfun(@(e) e(1), edges(:))'; w.hi = cellfun(@(e) e(end), edges(:))';
        sh = w.shape;
        w.abstract_state = @(x) ddma.flat_index(sh, ddma.locate(edges, x));
        f = w.abstract_state;
        w.contains = @(xc, xa) inside(edges, xc) && isequal(f(xc), xa);
    case 'composed'
        w.inner = varargin{1}; w.outer = varargin{2};
        fi = w.inner.abstract_state; fo = w.outer.abstract_state;
        w.abstract_state = @(x) fo(fi(x));
        ci = w.inner.contains; co = w.outer.contains;
        w.contains = @(xc, xa) ci(xc, fi(xc)) && co(fi(xc), xa);
    case 'box_membership'
        n = varargin{1};
        w.n = n;
        w.abstract_state = @(x) [x, x];
        w.contains = @(xc, xa) in_box(n, xc, xa);
    otherwise
        error('ddma:witness', 'unknown witness ''%s''', name);
end
end

function tf = inside(edges, x)
tf = true;
for j = 1:numel(edges)
    tf = tf && x(j) >= edges{j}(1) && x(j) <= edges{j}(end);
end
end

function tf = in_box(n, xc, xa)
x = double(xc(:)'); z = double(xa(:)');
if numel(x) ~= n || numel(z) ~= 2 * n
    error('ddma:witness', 'expected a state of size %d and a box of size %d', n, 2 * n);
end
lo = z(1:n); hi = z(n + 1:end);
tf = all(lo <= hi) && all(lo <= x) && all(x <= hi);
end
