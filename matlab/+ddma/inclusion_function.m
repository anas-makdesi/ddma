function F = inclusion_function(fn, n_x, n_u, n_w, varargin)
%INCLUSION_FUNCTION An inclusion function [f] of f(x, u, w) as a record.
%   F = ddma.inclusion_function(fn, n_x, n_u, n_w, 'n_out', n_x, 'name', '', 'source', c,
%   'origin', '', 'certified', true, 'results', {}, 'additive_disturbance', [],
%   'n_evaluations', []): for boxes of z = (x, u, w), a box that contains every value of f
%   (Harapanahalli, Jafarpour and Coogan, ADHS 2024, Def. 1; ddma writes [f] for the
%   source's F). fn(z_lo, z_hi) -> [lo, hi]: rows of boxes of z (k x (n_x + n_u + n_w)) to
%   rows of boxes (k x n_out). source: the citation of the construction (default Def. 1);
%   origin: where f and any bounds come from; certified: false when an ingredient (such as
%   Jacobian bounds) is assumed but not known to hold; results: theory-register IDs the
%   construction rests on; additive_disturbance: {w_lo, w_hi} when the image already
%   contains an additive disturbance box (then n_w is 0); n_evaluations: handle counting
%   evaluations of the underlying map.
%   Fields: the options, n_x, n_u, n_w, n_z, and
%     [lo, hi] = F.image(x_lo, x_hi, u_lo, u_hi, w_lo, w_hi)   omitted or [] input or
%         disturbance boxes are empty (n_u or n_w 0) or, for u_hi / w_hi, equal to the
%         lower bound (a point); one row of u or w is used for every row of x;
%     [lo, hi] = F.of_z(z_lo, z_hi)
%     a = F.assumption(domain)   that F is an inclusion function of f on domain;
%     F.guarantee                containment ('model_containment') under that assumption.
%   The bounds are not widened (ddma.embedding_system widens by a relative 1e-12).
%   Constructions: ddma.natural_inclusion, ddma.jacobian_inclusion,
%   ddma.mixed_jacobian_inclusion, ddma.linear_feedback_inclusion,
%   ddma.decomposition_inclusion, ddma.jacobian_bound_inclusion.
%   Python ddma.embedding.InclusionFunction.
if nargin < 3 || isempty(n_u), n_u = 0; end
if nargin < 4 || isempty(n_w), n_w = 0; end
d = struct('n_out', [], 'name', '', 'source', [], 'origin', '', 'certified', true, ...
           'results', {{}}, 'additive_disturbance', [], 'n_evaluations', []);
o = ddma.internal.name_values(d, varargin);
if isempty(o.source)
    o.source = ddma.citation('harapanahalli2024immrax', 'Def. 1 (inclusion function)');
end
if isempty(o.n_out), o.n_out = n_x; end
if ~isa(fn, 'function_handle'), error('ddma:inclusion_function', 'fn must be a function handle'); end
F = struct('type', 'inclusion_function', 'name', o.name, 'n_x', double(n_x), ...
           'n_u', double(n_u), 'n_w', double(n_w), 'n_z', double(n_x + n_u + n_w), ...
           'n_out', double(o.n_out), 'source', o.source, 'origin', o.origin, ...
           'certified', logical(o.certified), 'results', {ddma.internal.result_ids(o.results)}, ...
           'additive_disturbance', {o.additive_disturbance});
F.fn = fn;
nx = F.n_x; nu = F.n_u; nw = F.n_w; nout = F.n_out;
F.of_z = @(z_lo, z_hi) incl_of_z(fn, nout, z_lo, z_hi);
F.image = @(varargin) incl_image(fn, nx, nu, nw, nout, varargin{:});
F.assumption = @(varargin) incl_assumption(F, varargin{:});
F.guarantee = ddma.guarantee(ddma.claim('model_containment'), ...
    'assumptions', {incl_assumption(F)}, 'sources', {F.source}, ...
    'note', 'floating-point bounds, not outward-rounded');
if isempty(o.n_evaluations)
    F.n_evaluations = @() 0;
else
    F.n_evaluations = o.n_evaluations;
end
end

function [lo, hi] = incl_image(fn, nx, nu, nw, nout, x_lo, x_hi, u_lo, u_hi, w_lo, w_hi)
if nargin < 8, u_lo = []; end
if nargin < 9, u_hi = []; end
if nargin < 10, w_lo = []; end
if nargin < 11, w_hi = []; end
k = size(x_lo, 1);
x_lo = incl_rows(x_lo, k, nx, 'x_lo'); x_hi = incl_rows(x_hi, k, nx, 'x_hi');
u_lo = incl_rows(u_lo, k, nu, 'u_lo');
if isempty(u_hi), u_hi = u_lo; else, u_hi = incl_rows(u_hi, k, nu, 'u_hi'); end
w_lo = incl_rows(w_lo, k, nw, 'w_lo');
if isempty(w_hi), w_hi = w_lo; else, w_hi = incl_rows(w_hi, k, nw, 'w_hi'); end
z_lo = [x_lo, u_lo, w_lo]; z_hi = [x_hi, u_hi, w_hi];
if any(z_lo(:) > z_hi(:)) || any(isnan(z_lo(:))) || any(isnan(z_hi(:)))
    error('ddma:inclusion_function', 'every box needs lo <= hi');
end
[lo, hi] = incl_of_z(fn, nout, z_lo, z_hi);
end

function a = incl_rows(a, k, n, name)
% a as k x n rows (one row repeated; [] means zeros)
if n == 0, a = zeros(k, 0); return, end
if isempty(a), a = zeros(1, n); end
a = double(a);
if isvector(a) && size(a, 2) ~= n && numel(a) == n, a = a(:)'; end
if size(a, 2) ~= n
    error('ddma:inclusion_function', '%s must have %d columns, got %d', name, n, size(a, 2));
end
if size(a, 1) == 1 && k > 1, a = repmat(a, k, 1); end
if size(a, 1) ~= k
    error('ddma:inclusion_function', '%s must have %d rows, got %d', name, k, size(a, 1));
end
end

function [lo, hi] = incl_of_z(fn, nout, z_lo, z_hi)
k = size(z_lo, 1);
[lo, hi] = fn(double(z_lo), double(z_hi));
if ~isequal(size(lo), [k nout]) || ~isequal(size(hi), [k nout])
    error('ddma:inclusion_function', ['an inclusion function must return two arrays of ' ...
          'size %d x %d, got %s and %s'], k, nout, mat2str(size(lo)), mat2str(size(hi)));
end
if any(lo(:) > hi(:) + 1e-9 * (1 + abs(hi(:))))
    error('ddma:inclusion_function', 'the inclusion function returned lo > hi');
end
l = min(lo, hi); hi = max(lo, hi); lo = l;
end

function a = incl_assumption(F, domain)
if nargin < 2, domain = 'the boxes used'; end
nm = F.name; if isempty(nm), nm = 'given'; end
s = sprintf(['[f] (%s) contains f(x, u, w) for every (x, u, w) in the argument boxes, ' ...
    'on %s (Def. 1)'], nm, domain);
if ~isempty(F.origin), s = [s, '; from: ', F.origin]; end
a = ddma.assumption('inclusion_function', 'statement', s, 'origin', 'given', ...
    'parameters', struct('n_x', F.n_x, 'n_u', F.n_u, 'n_w', F.n_w), ...
    'certified', F.certified, 'source', F.source, 'results', F.results);
end
