function [Z, Y] = transitions_to_data(X, U, Xnext, g)
%TRANSITIONS_TO_DATA Data (z_i, r_i) = ((x_i, u_i), x_i^+ - g(x_i, u_i)) for learning f + W.
%   g (optional): handle g(X, U) -> K x nx of the known part. Same as the Python function.
%   X may also be a ddma.transition_data struct: ddma.transitions_to_data(D) or
%   ddma.transitions_to_data(D, [], [], g) (roadmap M1.4).
if isstruct(X)
    if nargin >= 2 && ~isempty(U) || nargin >= 3 && ~isempty(Xnext)
        error('ddma:transitions_to_data', 'pass a transition_data struct alone, without U and Xnext');
    end
    [X, U, Xnext] = ddma.transition_arrays(X);
end
Y = Xnext;
if nargin >= 4 && ~isempty(g), Y = Xnext - g(X, U); end
Z = [X, U];
end
