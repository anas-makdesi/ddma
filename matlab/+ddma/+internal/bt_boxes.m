function [X0, U] = bt_boxes(bt, X0, U)
%BT_BOXES The boxes X0 and U of a peak error bound, with their defaults (internal).
%   X0 defaults to the concrete system's initial set when it is a bounded box, or {0} when
%   it declares none (initial set = state space); U to its input space (a box). A box may
%   be given as a ddma.box or as {lo, hi}; both must be bounded, of the right dimension.
%   Python ddma.reduction._boxes.
T = bt.concrete;
n = T.n_x; m = T.n_u;
init = T.initial;
% MATLAB records always hold an initial set (default: the state space), so 'none declared'
% is read as 'initial set = an unbounded state space' (Python: init is state_space); an
% initial set equal to a bounded state space is the user's box and is used
ss = T.state_space;
unbounded_ss = isstruct(ss) && isfield(ss, 'lo') && ~all(isfinite([ss.lo, ss.hi]));
if isempty(init) || (unbounded_ss && ddma.internal.same_set(init, ss))
    init = ddma.box(zeros(1, n), zeros(1, n));
elseif isempty(X0) && ~(isstruct(init) && strcmp(init.type, 'box'))
    error('ddma:peak_error_bound', 'the system''s initial set is not a box: give the box X0');
end
if isempty(X0), X0 = init; end
X0 = as_box(X0, n, 'X0');
inp = T.input_space;
if isempty(U)
    if isstruct(inp) && strcmp(inp.type, 'box'), U = inp;
    else, error('ddma:peak_error_bound', 'give the box U');
    end
end
U = as_box(U, m, 'U');
end

function B = as_box(S, n, name)
if iscell(S), S = ddma.box(S{1}, S{2}); end
if ~(isstruct(S) && isfield(S, 'type') && strcmp(S.type, 'box'))
    error('ddma:peak_error_bound', '%s must be a box', name);
end
if numel(S.lo) ~= n, error('ddma:peak_error_bound', '%s must have dimension %d', name, n); end
if ~all(isfinite([S.lo, S.hi])), error('ddma:peak_error_bound', '%s must be bounded', name); end
B = S;
end
