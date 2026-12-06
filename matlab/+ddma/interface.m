function f = interface(name, varargin)
%INTERFACE The concrete inputs that answer an abstract input (roadmap M1.1).
%   ddma.interface('same_input')            u_c = u_a (thesis Prop. 15; Reissig et al. 2017)
%   ddma.interface('cell_inputs', edges)    any u in the input cell U_p (proof of thesis Thm. 3)
%   Handle concrete_inputs(x_c, x_a, u_a): the abstract input itself (same_input) or the
%   input cell U_p of the MATLAB flat index p as a ddma.box (cell_inputs). For a finite
%   input set pass the ddma.point_partition instead of the edges: the answer is the
%   one-point ddma.finite_set {u_p} (roadmap M1.3).
%   Python ddma.core.SameInput, CellInputs.
f = struct('type', 'interface', 'name', name);
switch name
    case 'same_input'
        f.concrete_inputs = @(xc, xa, ua) ua;
    case 'cell_inputs'
        edges = varargin{1};
        if isstruct(edges) && strcmp(edges.type, 'finite_point_partition')
            % finite input set (roadmap M1.3): the cell is the one point u_p
            f.shape = edges.n_cells;
            f.concrete_inputs = @(xc, xa, ua) edges.cell(ua);
        else
            f.shape = ddma.grid_shape(edges);
            f.concrete_inputs = @(xc, xa, ua) cell_box(edges, f.shape, ua);
        end
    otherwise
        error('ddma:interface', 'unknown interface ''%s''', name);
end
end

function B = cell_box(edges, shape, p)
[lo, hi] = ddma.cell_bounds(edges, ddma.all_subs_of(shape, p));
B = ddma.box(lo, hi);
end
