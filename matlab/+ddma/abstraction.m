function A = abstraction(Xedges, Uedges, S, g_bounds, features, assumption, lazy, backend)
%ABSTRACTION Symbolic abstraction of x+ in f(x,u) + g(x,u) + W from a fitted map S.
%   A = ddma.abstraction(Xedges, Uedges, S, g_bounds, features, assumption)
%     Xedges, Uedges: state and input partitions (cell arrays of edges);
%     S: map of f + W from ddma.fit or ddma.bd_fit, on the (x, u) coordinates listed in
%        features (default all), whose partition must be the projection of Xedges x Uedges;
%     g_bounds: [] (g = 0) or handle [glo, ghi] = g_bounds(xlo, xhi, ulo, uhi);
%     assumption: [] or 2 x nx [lo; hi] state box for assume-guarantee contracts
%        (use -Inf/Inf for free coordinates; finite bounds on cell edges).
%   A.first, A.last: nQ x nP x nx (0-based successor cell ranges), A.enabled: nQ x nP.
%   Cells are numbered in column-major order. A.opts keeps g_bounds, features and
%   assumption for ddma.abstraction_refresh.
%   lazy = true: no transitions are stored (A.first, A.last, A.enabled are empty; A.S
%   keeps the map). ddma.safety then evaluates a transition only when its scan reaches
%   it: states outside the safe set are never expanded and each state stops at its first
%   good input. Memory O(nQ) instead of O(nQ nP); same winning set. ddma.controller_input
%   computes the allowed inputs on demand. reach_avoid needs an eager abstraction.
%   Same as the Python SymbolicAbstraction(..., lazy=True).
%   backend: 'auto' (default: the MEX kernel ddma_abs_mex if built, on all cores, see
%   ddma.set_num_threads), 'mex' or 'matlab'. All give the same abstraction.
%   Model contract (roadmap M1.2): S may also be a model with a handle S.successor_box
%   (ddma.box_dynamics, ddma.msm_dynamics), whose boxes contain every successor, g
%   included (then g_bounds and features must be empty). Its boxes are computed in MATLAB
%   and clipped to the partition. ddma.msm_dynamics of the data gives the same
%   abstraction as ddma.fit of the same data on the same partition.
%   Finite inputs (roadmap M1.3): Uedges may be a ddma.point_partition of a finite input
%   set; input p is then the single input u_p (see ddma.point_partition). A.Upoints keeps
%   the points and A.Usubs their cells in the map's input grid (0-based).
Upoints = [];
if isstruct(Uedges) && isfield(Uedges, 'type') && strcmp(Uedges.type, 'finite_point_partition')
    Upoints = Uedges.points; Uedges = {};
elseif ~iscell(Uedges)
    error('ddma:abstraction', 'Uedges must be a cell array of edges or a ddma.point_partition');
end
nx = numel(Xedges); nu = numel(Uedges);
if ~isempty(Upoints), nu = size(Upoints, 2); end
if nargin < 4, g_bounds = []; end
if nargin < 5 || isempty(features), features = 1:(nx + nu); end
if nargin < 6, assumption = []; end
if nargin < 7 || isempty(lazy), lazy = false; end
if nargin < 8 || isempty(backend), backend = 'auto'; end
if ~any(strcmp(backend, {'auto', 'mex', 'matlab'}))
    error('ddma:abstraction', 'backend must be ''auto'', ''mex'' or ''matlab''');
end
if strcmp(backend, 'mex') && exist('ddma_abs_mex', 'file') ~= 3
    error('ddma:abstraction', 'ddma_abs_mex is not built (run build_mex)');
end
generic = isstruct(S) && isfield(S, 'successor_box');
if generic
    % model contract (M1.2): S's successor boxes already contain g; evaluated in MATLAB
    if ~isempty(g_bounds) || ~isequal(features(:)', 1:(nx + nu))
        error('ddma:abstraction', ['a model with successor_box already includes g and ' ...
            'all of (x, u): pass g_bounds and features to its constructor']);
    end
    if strcmp(backend, 'mex')
        error('ddma:abstraction', 'a model with successor_box is evaluated in MATLAB');
    end
    backend = 'matlab';
elseif isempty(Upoints)
    joint = [Xedges(:); Uedges(:)];
    for k = 1:numel(features)
        if ~isequal(joint{features(k)}(:), S.edges{k}(:))
            error('ddma:abstraction', 'S.edges must equal the state x input partition on features');
        end
    end
end
Usubs = zeros(size(Upoints, 1), nu);
if ~isempty(Upoints) && ~generic
    % the map is read at the cell of its input grid that contains each point
    for k = 1:numel(features)
        j = features(k); e = S.edges{k}(:);
        if j <= nx
            if ~isequal(e, Xedges{j}(:))
                error('ddma:abstraction', ['S.edges must equal the state partition on the ' ...
                    'state coordinates of features']);
            end
            continue
        end
        v = Upoints(:, j - nx);
        if any(v < e(1)) || any(v > e(end))
            error('ddma:abstraction', 'some input points lie outside the input box of S');
        end
        Usubs(:, j - nx) = min(max(ddma.searchsorted(e, v, 'right') - 1, 0), numel(e) - 2);
    end
end
shX = ddma.grid_shape(Xedges); shU = ddma.grid_shape(Uedges);
if ~isempty(Upoints), shU = size(Upoints, 1); end
nQ = prod(shX); nP = prod(shU);
A = struct('Xedges', {Xedges}, 'Uedges', {Uedges}, 'shapeX', shX, 'shapeU', shU, ...
           'first', zeros(0, 0, nx, 'int32'), 'last', zeros(0, 0, nx, 'int32'), ...
           'enabled', false(0, 0), 'lazy', logical(lazy));
if ~isempty(Upoints), A.Upoints = Upoints; A.Usubs = Usubs; end
A.opts = struct('g_bounds', {g_bounds}, 'features', features, 'assumption', assumption, ...
                'backend', backend);
if A.lazy
    A.S = S;
    return
end
A.first = zeros(nQ, nP, nx, 'int32'); A.last = A.first; A.enabled = false(nQ, nP);
A = ddma.internal.abstraction_rows(A, S, (1:nQ)');
end
