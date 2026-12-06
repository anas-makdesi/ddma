function M = set_valued_map(fun, Z, n_r, varargin)
%SET_VALUED_MAP Static set-valued map F(z) = {fun(z, w) : w in W} on a domain Z (roadmap M1.5).
%   M = ddma.set_valued_map(fun, Z, n_r, ...) with fun a handle on rows (z: k x n_z,
%   w: k x n_w; returns k x n_r) and Z a set with a dimension (ddma.box). Name-value options:
%   'disturbance' (ddma.uncertainty or a set, taken as its support), 'n_w' (default: the
%   support's dim), 'name', 'input_names', 'disturbance_names', 'value_names'.
%   Struct with type 'set_valued_map', class 'SetValuedMap', fun, domain, n_z, n_r, n_w,
%   disturbance, time (type 'static_map': a map has no time), n_x = 0 and n_u = n_z (for
%   code written against the provisional benchmark struct), and the handle evaluate(z[, w])
%   (w = 0 when omitted; one row of w is used for every row of z). Python's sample_pairs
%   has no MATLAB twin yet: draw z from Z and w from W, then evaluate.
%   Python: ddma.core.SetValuedMap (field 'function'; MATLAB uses 'fun', a keyword clash).
d = struct('disturbance', [], 'n_w', [], 'name', '', 'input_names', {{}}, ...
           'disturbance_names', {{}}, 'value_names', {{}});
o = ddma.internal.name_values(d, varargin);
if ~isa(fun, 'function_handle'), error('ddma:set_valued_map', 'fun must be a function handle'); end
if ~(isstruct(Z) && isfield(Z, 'dim'))
    error('ddma:set_valued_map', 'the domain needs a dimension (e.g. ddma.box)');
end
dist = o.disturbance;
if ~isempty(dist) && ~(isstruct(dist) && isfield(dist, 'type') && strcmp(dist.type, 'uncertainty'))
    dist = ddma.uncertainty('support', dist);
end
n_w = o.n_w;
if isempty(n_w)
    if isempty(dist), n_w = 0;
    elseif isstruct(dist.support) && isfield(dist.support, 'dim'), n_w = dist.support.dim;
    else, error('ddma:set_valued_map', 'give n_w: the disturbance support has no dimension');
    end
end
if ~isempty(dist) && isstruct(dist.support) && isfield(dist.support, 'dim') && ...
        dist.support.dim ~= n_w
    error('ddma:set_valued_map', 'n_w is %d but the disturbance support has dim %d', n_w, ...
          dist.support.dim);
end
M = struct('type', 'set_valued_map', 'class', 'SetValuedMap', 'name', o.name);
M.fun = fun;
M.domain = Z;
M.disturbance = dist;
M.n_z = Z.dim; M.n_r = n_r; M.n_w = n_w; M.n_x = 0; M.n_u = Z.dim;
M.time = struct('type', 'static_map');
M.input_names = o.input_names;
M.disturbance_names = o.disturbance_names;
M.value_names = o.value_names;
M.evaluate = @(z, varargin) map_eval(fun, M.n_z, n_w, n_r, z, varargin{:});
end

function y = map_eval(fun, n_z, n_w, n_r, z, w)
k = size(z, 1);
if nargin < 6 || isempty(w), w = zeros(k, n_w); end
if size(w, 1) == 1 && k > 1, w = repmat(w, k, 1); end
if size(z, 2) ~= n_z || size(w, 2) ~= n_w
    error('ddma:set_valued_map', 'z, w must have %d, %d columns', n_z, n_w);
end
y = fun(z, w);
if ~isequal(size(y), [k, n_r])
    error('ddma:set_valued_map', 'the map returned size %s, expected %d x %d', ...
          mat2str(size(y)), k, n_r);
end
end
