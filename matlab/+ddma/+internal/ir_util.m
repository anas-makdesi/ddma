function varargout = ir_util(what, varargin)
%IR_UTIL Shared helpers of interval reachability (internal).
%   [lo, hi] = ir_util('widen', lo, hi): outward margin 1e-12 relative (Python MARGIN).
%   [lo, hi] = ir_util('box', W, n_w): W = {lo, hi}, a ddma.box or [] (only for n_w = 0).
%   [lo, hi] = ir_util('cells', lo, hi, n); u = ir_util('inputs', u, k).
%   a = ir_util('integration', integration, tau): the uncertified integration assumption.
%   a = ir_util('merge', name, parts, source, parameters): one assumption from several.
%   c = ir_util('cite', key, location): a citation (shorthand).
switch what
    case 'widen'
        lo = varargin{1}; hi = varargin{2}; m = 1e-12;
        varargout = {lo - m * (1 + abs(lo)), hi + m * (1 + abs(hi))};
    case 'box'
        W = varargin{1}; n_w = varargin{2};
        if isempty(W)
            if n_w
                error('ddma:interval_reachability', ['W is required when the system has ' ...
                      'disturbance coordinates']);
            end
            varargout = {zeros(1, 0), zeros(1, 0)}; return
        end
        if isstruct(W), lo = W.lo; hi = W.hi; else, lo = W{1}; hi = W{2}; end
        lo = double(lo(:)'); hi = double(hi(:)');
        if isscalar(lo), lo = repmat(lo, 1, n_w); end
        if isscalar(hi), hi = repmat(hi, 1, n_w); end
        if numel(lo) ~= n_w || numel(hi) ~= n_w
            error('ddma:interval_reachability', 'W must have %d coordinates', n_w);
        end
        if any(lo > hi), error('ddma:interval_reachability', 'W needs lo <= hi'); end
        varargout = {lo, hi};
    case 'cells'
        lo = double(varargin{1}); hi = double(varargin{2}); n = varargin{3};
        if ~isequal(size(lo), size(hi)) || size(lo, 2) ~= n || any(lo(:) > hi(:))
            error('ddma:interval_reachability', 'boxes must be k x %d arrays with lo <= hi', n);
        end
        varargout = {lo, hi};
    case 'inputs'
        u = varargin{1}; k = varargin{2};
        if isempty(u), varargout = {zeros(k, 0)}; return, end
        if size(u, 1) == 1 && k > 1, u = repmat(u, k, 1); end
        if size(u, 1) ~= k
            error('ddma:interval_reachability', 'u needs one row per box (or one row)');
        end
        varargout = {double(u)};
    case 'integration'
        I = varargin{1}; tau = varargin{2};
        if isempty(tau), ts = 'None'; else, ts = sprintf('%g', tau); end
        varargout = {ddma.assumption('integration', 'statement', sprintf(['the numerical ' ...
            'solution over tau = %s (%s) equals the exact flow; its error is not bounded ' ...
            '(as in TIRA, meyer2019tira Sec. 2), and the solutions exist and are unique'], ...
            ts, describe(I)), 'parameters', I, 'certified', false)};
    case 'merge'
        name = varargin{1}; parts = varargin{2}; src = varargin{3};
        if numel(varargin) >= 4, par = varargin{4}; else, par = struct(); end
        parts = parts(~cellfun(@isempty, parts));
        res = {};
        for p = 1:numel(parts), res = [res, parts{p}.results]; end %#ok<AGROW>
        st = strjoin(cellfun(@(p) p.statement, parts, 'UniformOutput', false), '; ');
        est = any(cellfun(@(p) strcmp(p.origin, 'estimated'), parts));
        if est, origin = 'estimated'; else, origin = 'given'; end
        varargout = {ddma.assumption(name, 'statement', st, 'origin', origin, ...
            'parameters', par, 'certified', all(cellfun(@(p) p.certified, parts)), ...
            'source', src, 'results', res)};
    case 'cite'
        varargout = {ddma.citation(varargin{1}, varargin{2})};
end
end

function s = describe(I)
f = fieldnames(I); c = cell(1, numel(f));
for k = 1:numel(f)
    v = I.(f{k});
    if ischar(v), c{k} = sprintf('%s: %s', f{k}, v); else, c{k} = sprintf('%s: %g', f{k}, v); end
end
s = strjoin(c, ', ');
end
