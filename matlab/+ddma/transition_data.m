function D = transition_data(X, U, Xnext, varargin)
%TRANSITION_DATA Transitions (x_i, u_i, x_i^+) with optional measured outputs (roadmap M1.4).
%   D = ddma.transition_data(X, U, Xnext) with X, Xnext N x n_x (exact states and
%   successors) and U N x n_u (n_u may be 0). Name-value options 'outputs' and
%   'successor_outputs' (N x n_y): measured outputs y = H(x) + v of the states and of the
%   successors; H and v belong to the system, not to the data. Output-only data: pass
%   X = [] and Xnext = [] with both outputs. Rows are transitions: N scalars are a column
%   (Python reads a 1-D array as N scalars).
%   With n_x = 0 (static map, X = zeros(N, 0)) Xnext holds the map's values, of any width.
%   Struct with type 'transition_data', n, n_x, n_u, n_y (n_x, n_y are [] when absent),
%   states, inputs, successors, outputs, successor_outputs (absent fields are []) and
%   has_states. ddma.transition_arrays(D) gives X, U, Xnext and ddma.transitions_to_data(D)
%   the regression data. Same as the Python ddma.TransitionData (to_dict); every function
%   still takes plain arrays.
o = ddma.internal.name_values(struct('outputs', [], 'successor_outputs', []), varargin);
if nargin < 2 || isempty(U) && size(U, 1) == 0 && size(U, 2) == 0
    error('ddma:transition_data', 'inputs are required (an N x 0 array when there are none)');
end
U = as_matrix(U, 'inputs');
n = size(U, 1);
has_x = ~(isempty(X) && size(X, 2) == 0 && size(X, 1) == 0);
has_xn = ~(isempty(Xnext) && size(Xnext, 2) == 0 && size(Xnext, 1) == 0);
if has_x ~= has_xn
    error('ddma:transition_data', 'give both states and successors, or neither (output-only data)');
end
has_y = ~isequal(size(o.outputs), [0 0]);
has_yn = ~isequal(size(o.successor_outputs), [0 0]);
Y = []; Yn = [];
if has_y, Y = as_matrix(o.outputs, 'outputs'); end
if has_yn, Yn = as_matrix(o.successor_outputs, 'successor_outputs'); end
if ~has_x && ~(has_y && has_yn)
    error('ddma:transition_data', 'output-only data needs both outputs and successor_outputs');
end
if has_x
    X = as_matrix(X, 'states'); Xnext = as_matrix(Xnext, 'successors');
    check_rows(X, n, 'states'); check_rows(Xnext, n, 'successors');
    if size(X, 2) ~= size(Xnext, 2) && size(X, 2) ~= 0
        error('ddma:transition_data', 'states have %d columns but successors %d', ...
            size(X, 2), size(Xnext, 2));
    end
    n_x = size(X, 2);
else
    X = []; Xnext = []; n_x = [];
end
if has_y, check_rows(Y, n, 'outputs'); end
if has_yn, check_rows(Yn, n, 'successor_outputs'); end
if has_y && has_yn && size(Y, 2) ~= size(Yn, 2)
    error('ddma:transition_data', 'outputs have %d columns but successor_outputs %d', ...
        size(Y, 2), size(Yn, 2));
end
n_y = [];
if has_y, n_y = size(Y, 2); elseif has_yn, n_y = size(Yn, 2); end
D = struct('type', 'transition_data', 'n', n, 'n_x', n_x, 'n_u', size(U, 2), 'n_y', n_y, ...
    'states', X, 'inputs', U, 'successors', Xnext, 'outputs', Y, 'successor_outputs', Yn, ...
    'has_states', has_x);
end

function a = as_matrix(a, name)
a = double(a);
if ndims(a) ~= 2, error('ddma:transition_data', '%s must be an N x d array', name); end
if any(~isfinite(a(:))), error('ddma:transition_data', '%s must be finite', name); end
end

function check_rows(a, n, name)
if size(a, 1) ~= n
    error('ddma:transition_data', '%s has %d rows but inputs have %d', name, size(a, 1), n);
end
end
