function C = rc_controller(H, inputs, g, model)
%RC_CONTROLLER The refined controller of a finite-horizon grid controller (internal).
%   With a reduced model (R-0036, Theorem 1; Python ReducedModelController): memory struct
%   (xr, k); the plant is read once. With model = [] (Python StateFeedbackHorizonController):
%   memory is the step k and the plant state is measured at every step (Reissig et al. 2017,
%   Thm. VI.3 with a step counter). See ddma.control_through_reduction.
A = H.abstraction;
C = struct('type', 'horizon_refined_controller', 'horizon', H.horizon, 'inputs', inputs, ...
    'guarantee', g, 'measures_plant', isempty(model));
C.controller = H;
if isempty(model)
    C.certified = @(x0) certified(H, A, as_rows(x0, size(A.Xedges(:), 1)));
    C.start = @(x0) start_full(H, A, x0);
    C.choose = @(x, mem, varargin) choose(H, A, inputs, x, mem, varargin{:});
    C.update = @(mem, varargin) mem + 1;
else
    C.model = model;
    C.certified = @(x0) certified(H, A, model.pair(as_rows(x0, size(model.M, 2))));
    C.start = @(x0) start_red(H, A, model, x0);
    C.choose = @(x, mem, varargin) choose_red(H, A, inputs, mem, varargin{:});
    C.update = @(mem, p, varargin) update_red(model, inputs, mem, p);
end
end

function x = as_rows(x, n)
% a single state given as a column is one row (as Python's 1-D array)
x = double(x);
if isvector(x) && numel(x) == n, x = x(:)'; end
end

function tf = certified(H, A, z)
tf = false(size(z, 1), 1);
for i = 1:size(z, 1)
    q = cell_of(A, z(i, :));
    if ~isempty(q), tf(i) = H.domains(1, q); end
end
end

function q = cell_of(A, z)
q = [];
for j = 1:numel(A.Xedges)
    e = A.Xedges{j};
    if z(j) < e(1) || z(j) > e(end), return, end
end
q = ddma.flat_index(A.shapeX, ddma.locate(A.Xedges, z));
end

function m = start_full(H, A, x0)
m = [];
if certified(H, A, double(x0(:)')), m = 0; end
end

function m = start_red(H, A, model, x0)
m = [];
xr = model.pair(double(x0(:)'));
if certified(H, A, xr), m = struct('xr', xr, 'k', 0); end
end

function [u, p] = pick_input(H, inputs, q, k, pick, rs)
u = []; p = [];
ps = H.allowed_inputs(q, k);
if isempty(ps), return, end
switch pick
    case 'center', p = ps(1);
    case 'random'
        if isempty(rs), p = ps(randi(numel(ps))); else, p = ps(randi(rs, numel(ps))); end
    otherwise, error('ddma:reduced_control', 'pick must be ''center'' or ''random''');
end
u = inputs(p, :);
end

function [u, p] = choose(H, A, inputs, x, k, pick, rs)
if nargin < 6, pick = 'center'; end
if nargin < 7, rs = []; end
u = []; p = [];
if isempty(k) || k > H.horizon, return, end
q = cell_of(A, double(x(:)'));
if isempty(q), return, end
[u, p] = pick_input(H, inputs, q, k, pick, rs);
end

function [u, p] = choose_red(H, A, inputs, mem, pick, rs)
if nargin < 5, pick = 'center'; end
if nargin < 6, rs = []; end
u = []; p = [];
if isempty(mem) || mem.k > H.horizon, return, end
q = cell_of(A, mem.xr);
if isempty(q), return, end
[u, p] = pick_input(H, inputs, q, mem.k, pick, rs);
end

function m = update_red(model, inputs, mem, p)
if isempty(p) || ~isscalar(p) || p < 1 || p > size(inputs, 1) || p ~= round(p)
    error('ddma:reduced_control', 'p must index an input point (1..%d)', size(inputs, 1));
end
m = struct('xr', model.step(mem.xr, inputs(p, :)), 'k', mem.k + 1);
end
