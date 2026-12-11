function m = metric(name, varargin)
%METRIC A distance on an output set (core change "general distance"); Python ddma.core.Metric.
%   ddma.metric('norm', p): ||y - y'||_p, p >= 1 or 'inf' (default 'inf'); NormMetric.
%   ddma.metric('weighted_norm', w, p): ||diag(w) (y - y')||_p, w > 0; WeightedNorm.
%   ddma.metric('quadratic_norm', M): sqrt((y - y')' M (y - y')), M symmetric positive
%   semidefinite (a quadratic form as in girard2007constrained, Sec. 4.1, eq. (4.1), there of
%   the stacked pair); QuadraticNorm.
%   ddma.metric('pullback', base, G): base(G y, G y') for a matrix G; PullbackMetric.
%   ddma.metric('discrete'): 0 for equal outputs, 1 otherwise; DiscreteMetric.
%   Fields: type 'metric', name, the parameters, the flags symmetric, separating, triangle,
%   norm_induced (as Python to_dict) and the handle distance(a, b) (one value per row).
switch name
    case 'norm'
        p = 'inf'; if numel(varargin) >= 1, p = varargin{1}; end
        pv = pval(p);
        m = struct('type', 'metric', 'name', name, 'p', pdict(pv));
        m = flags(m, true, true, true, true);
        m.distance = @(a, b) pnorm(rows(a) - rows(b), pv);
    case 'weighted_norm'
        w = double(varargin{1}(:)');
        if isempty(w) || any(~isfinite(w)) || any(w <= 0)
            error('ddma:metric', 'weights must be finite and positive');
        end
        p = 'inf'; if numel(varargin) >= 2, p = varargin{2}; end
        pv = pval(p);
        m = struct('type', 'metric', 'name', name, 'weights', w, 'p', pdict(pv));
        m = flags(m, true, true, true, true);
        m.distance = @(a, b) pnorm(sized(rows(a) - rows(b), numel(w)) .* w, pv);
    case 'quadratic_norm'
        M = double(varargin{1});
        if ~ismatrix(M) || size(M, 1) ~= size(M, 2) || any(~isfinite(M(:)))
            error('ddma:metric', 'M must be a finite square matrix');
        end
        D = M - M'; if max(abs(D(:))) > 1e-12 + 1e-10 * max(abs(M(:)))
            error('ddma:metric', 'M must be symmetric');
        end
        M = (M + M') / 2;
        lam = eig(M); tol = 1e-12 * max(1, max(abs(lam)));
        if min(lam) < -tol, error('ddma:metric', 'M must be positive semidefinite'); end
        sep = min(lam) > tol;
        m = struct('type', 'metric', 'name', name, 'M', M);
        m = flags(m, true, sep, true, sep);
        m.distance = @(a, b) quad(sized(rows(a) - rows(b), size(M, 1)), M);
    case 'pullback'
        base = varargin{1}; G = double(varargin{2});
        inj = rank(G) == size(G, 2);
        m = struct('type', 'metric', 'name', name, 'base', base, 'map', G);
        m = flags(m, base.symmetric, inj && base.separating, base.triangle, ...
                  inj && base.norm_induced);
        m.distance = @(a, b) base.distance(rows(a) * G', rows(b) * G');
    case 'discrete'
        m = flags(struct('type', 'metric', 'name', name), true, true, true, false);
        m.distance = @discrete;
    otherwise
        error('ddma:metric', 'unknown distance ''%s''', name);
end
end

function m = flags(m, s, sep, tri, ni)
m.symmetric = logical(s); m.separating = logical(sep); m.triangle = logical(tri);
m.norm_induced = logical(ni);
end

function x = rows(a)
a = double(a); if isvector(a), x = a(:)'; else, x = a; end
end

function p = pval(p)
if ischar(p) || isstring(p)
    if any(strcmpi(p, {'inf', 'infinity', 'max'})), p = Inf; else, p = str2double(p); end
end
if ~(p >= 1), error('ddma:metric', 'a p-norm needs p >= 1'); end
end

function d = pdict(p)
if isinf(p), d = 'inf'; else, d = p; end
end

function v = pnorm(d, p)
if size(d, 2) == 0, v = zeros(size(d, 1), 1); return, end
if isinf(p), v = max(abs(d), [], 2); else, v = sum(abs(d) .^ p, 2) .^ (1 / p); end
end

function d = sized(d, n)
if size(d, 2) ~= n
    error('ddma:metric', 'the distance is for outputs of size %d, got %d', n, size(d, 2));
end
end

function v = discrete(a, b)
if isnumeric(a) && isnumeric(b) && ismatrix(a) && isequal(size(a), size(b)) && size(a, 1) > 1 ...
        && size(a, 2) > 1
    v = double(any(a ~= b, 2));
else
    v = double(~isequal(a, b));
end
end

function v = quad(d, M)
v = sqrt(max(sum((d * M) .* d, 2), 0));
end
