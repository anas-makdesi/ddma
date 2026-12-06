function w = witness(name, varargin)
%WITNESS A representation of the relation R as (concrete, abstract) pairs (roadmap M1.1).
%   ddma.witness('identity')                    R = {(x, x)} (thesis Prop. 15)
%   ddma.witness('cell_membership', edges)      R = {(x, q) : x in X_q} (thesis Thm. 3)
%   ddma.witness('composed', inner, outer)      composition of two functional witnesses
%   Fields: type, name, shape (for cell membership), and handle abstract_state (for cell
%   membership the MATLAB flat cell index: 1-based, column-major, as in ddma.abstraction).
%   Python ddma.core.Identity, CellMembership, ComposedWitness.
w = struct('type', 'witness', 'name', name);
switch name
    case 'identity'
        w.abstract_state = @(x) x;
    case 'cell_membership'
        edges = varargin{1};
        w.shape = ddma.grid_shape(edges);
        sh = w.shape;
        w.abstract_state = @(x) ddma.flat_index(sh, ddma.locate(edges, x));
    case 'composed'
        w.inner = varargin{1}; w.outer = varargin{2};
        fi = w.inner.abstract_state; fo = w.outer.abstract_state;
        w.abstract_state = @(x) fo(fi(x));
    otherwise
        error('ddma:witness', 'unknown witness ''%s''', name);
end
end
