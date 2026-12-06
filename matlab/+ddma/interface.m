function f = interface(name, varargin)
%INTERFACE The concrete inputs that answer an abstract input (roadmap M1.1).
%   ddma.interface('same_input')            u_c = u_a (thesis Prop. 15; Reissig et al. 2017)
%   ddma.interface('cell_inputs', edges)    any u in the input cell U_p (proof of thesis Thm. 3)
%   Python ddma.core.SameInput, CellInputs.
f = struct('type', 'interface', 'name', name);
switch name
    case 'same_input'
    case 'cell_inputs'
        f.shape = ddma.grid_shape(varargin{1});
    otherwise
        error('ddma:interface', 'unknown interface ''%s''', name);
end
end
