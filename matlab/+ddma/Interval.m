classdef Interval
    %INTERVAL Element-wise closed intervals [lo, hi] of arrays: natural inclusion functions.
    %   X = ddma.Interval(lo, hi) (hi defaults to lo: a degenerate interval) holds two arrays
    %   of the same size, lo <= hi, and stands for the box [lo, hi] element by element.
    %   Arithmetic and the functions below act on it with their minimal inclusion functions
    %   (the tightest interval containing the image over the argument boxes, each argument
    %   taken independently), so a function written with these operations, called with
    %   intervals, returns an interval that contains its values over the boxes: the
    %   natural inclusion function of Harapanahalli, Jafarpour and Coogan (ADHS 2024),
    %   Prop. 4. It can be loose when a variable occurs more than once (x .* x on [-1, 1]
    %   gives [-1, 1], x.^2 gives [0, 1]). Plain arrays mixed in are degenerate intervals.
    %
    %   Supported: + - .* ./ .^ (integer and real exponents), unary minus, * (matrix
    %   product, or scaling by a scalar), / by a scalar, indexing X(i, j) and end,
    %   [ , ] and [ ; ] concatenation, cat, reshape, permute, repmat, squeeze, ' and .',
    %   size (numel and isscalar see one object: use size), sin, cos, tan, atan, tanh, exp, log, sqrt, abs, min(a, b), max(a, b) (two
    %   arguments, element-wise), sum(X, dim), width, mid, contains. Anything else (for
    %   example comparisons, if X, or assigning into a part of X) raises an error, so an
    %   unsupported operation never returns a wrong bound silently. Build results by
    %   concatenation, e.g. f = @(x, u, w) [x(:, 2), -sin(x(:, 1)) + u(:, 1)].
    %
    %   Rounding: the bounds are computed in ordinary floating point, without outward
    %   rounding, as in the source's toolbox; code that turns them into guarantees widens
    %   them by a relative 1e-12 (ddma.embedding_system), a heuristic, not a proof.
    %   Python ddma.interval.Interval.

    properties
        lo   % lower bounds
        hi   % upper bounds
    end

    methods
        function o = Interval(lo, hi)
            %INTERVAL Construct [lo, hi]; hi defaults to lo.
            if nargin == 0, lo = 0; end
            if isa(lo, 'ddma.Interval')
                o = lo; return
            end
            if nargin < 2, hi = lo; end
            lo = double(lo); hi = double(hi);
            if ~isequal(size(lo), size(hi))
                if isscalar(lo), lo = lo + zeros(size(hi));
                elseif isscalar(hi), hi = hi + zeros(size(lo));
                else   % implicit expansion (zeros, not 0 * hi: 0 * Inf is NaN)
                    z = zeros(size(zeros(size(lo)) + zeros(size(hi))));
                    lo = lo + z; hi = hi + z;
                end
            end
            if any(isnan(lo(:))) || any(isnan(hi(:)))
                error('ddma:Interval', 'interval bounds must not be NaN');
            end
            if any(lo(:) > hi(:))
                error('ddma:Interval', 'an interval needs lo <= hi');
            end
            o.lo = lo; o.hi = hi;
        end

        % ------------------------------------------------------------ array protocol
        function varargout = size(a, varargin)
            %SIZE Size of the bound arrays.
            [varargout{1:max(nargout, 1)}] = size(a.lo, varargin{:});
        end

        function n = ndims(a)
            %NDIMS Number of dimensions of the bound arrays.
            n = ndims(a.lo);
        end

        function n = length(a)
            %LENGTH Length of the bound arrays.
            n = length(a.lo);
        end

        function tf = isempty(a)
            %ISEMPTY True when the bound arrays are empty.
            tf = isempty(a.lo);
        end

        function e = end(a, k, n)
            %END Last index along dimension k.
            sz = size(a.lo);
            if k < n
                e = sz(k);
            else
                e = prod(sz(k:end));
            end
        end

        function n = numArgumentsFromSubscript(~, ~, ~)
            %NUMARGUMENTSFROMSUBSCRIPT One output per indexing expression (MATLAB).
            n = 1;
        end

        function varargout = subsref(a, s)
            %SUBSREF X(i, j) indexes both bounds; X.lo, X.hi read them.
            switch s(1).type
                case '()'
                    r = ddma.Interval(a.lo(s(1).subs{:}), a.hi(s(1).subs{:}));
                case '.'
                    switch s(1).subs
                        case 'lo', r = a.lo;
                        case 'hi', r = a.hi;
                        otherwise
                            error('ddma:Interval', ['no field ''%s'' (call methods as ' ...
                                  'f(X), e.g. width(X))'], s(1).subs);
                    end
                otherwise
                    error('ddma:Interval', 'brace indexing is not defined for intervals');
            end
            if numel(s) > 1
                r = subsref(r, s(2:end));
            end
            varargout = {r};
        end

        function a = subsasgn(a, s, v) %#ok<INUSD>
            %SUBSASGN Refused: build intervals by concatenation instead.
            error('ddma:Interval', ['assigning into an interval is not supported; build ' ...
                  'the result by concatenation ([a, b], cat)']);
        end

        function r = horzcat(varargin)
            %HORZCAT [a, b, ...] of intervals and arrays.
            r = join(@horzcat, varargin);
        end

        function r = vertcat(varargin)
            %VERTCAT [a; b; ...] of intervals and arrays.
            r = join(@vertcat, varargin);
        end

        function r = cat(dim, varargin)
            %CAT Concatenation along dimension dim.
            r = join(@(varargin) cat(dim, varargin{:}), varargin);
        end

        function r = reshape(a, varargin)
            %RESHAPE Reshape both bounds.
            r = ddma.Interval(reshape(a.lo, varargin{:}), reshape(a.hi, varargin{:}));
        end

        function r = permute(a, order)
            %PERMUTE Permute the dimensions of both bounds.
            r = ddma.Interval(permute(a.lo, order), permute(a.hi, order));
        end

        function r = repmat(a, varargin)
            %REPMAT Replicate both bounds.
            r = ddma.Interval(repmat(a.lo, varargin{:}), repmat(a.hi, varargin{:}));
        end

        function r = squeeze(a)
            %SQUEEZE Remove singleton dimensions.
            r = ddma.Interval(squeeze(a.lo), squeeze(a.hi));
        end

        function r = transpose(a)
            %TRANSPOSE X.'
            r = ddma.Interval(a.lo.', a.hi.');
        end

        function r = ctranspose(a)
            %CTRANSPOSE X' (real intervals: the transpose).
            r = ddma.Interval(a.lo.', a.hi.');
        end

        function w = width(a)
            %WIDTH hi - lo.
            w = a.hi - a.lo;
        end

        function m = mid(a)
            %MID Midpoint (lo + hi) / 2.
            m = 0.5 * (a.lo + a.hi);
        end

        function tf = contains(a, x)
            %CONTAINS Element-wise lo <= x <= hi.
            tf = a.lo <= x & x <= a.hi;
        end

        function r = sum(a, dim)
            %SUM Sum along dim (default: the first non-singleton dimension, as MATLAB's sum):
            %   sums of the lower and upper bounds.
            if nargin < 2
                r = ddma.Interval(sum(a.lo), sum(a.hi));
            else
                r = ddma.Interval(sum(a.lo, dim), sum(a.hi, dim));
            end
        end

        % ---------------------------------------------------------------- arithmetic
        function r = uminus(a)
            %UMINUS -X.
            r = ddma.Interval(-a.hi, -a.lo);
        end

        function r = uplus(a)
            %UPLUS +X.
            r = a;
        end

        function r = plus(a, b)
            %PLUS a + b.
            a = ddma.Interval(a); b = ddma.Interval(b);
            r = ddma.Interval(a.lo + b.lo, a.hi + b.hi);
        end

        function r = minus(a, b)
            %MINUS a - b.
            a = ddma.Interval(a); b = ddma.Interval(b);
            r = ddma.Interval(a.lo - b.hi, a.hi - b.lo);
        end

        function r = times(a, b)
            %TIMES a .* b (minimal: the hull of the four bound products).
            r = mul(ddma.Interval(a), ddma.Interval(b));
        end

        function r = rdivide(a, b)
            %RDIVIDE a ./ b (an interval containing 0 in b gives an unbounded result).
            r = mul(ddma.Interval(a), reciprocal(ddma.Interval(b)));
        end

        function r = ldivide(a, b)
            %LDIVIDE a .\ b.
            r = rdivide(b, a);
        end

        function r = mtimes(a, b)
            %MTIMES a * b: scaling when one factor is a scalar, else the interval matrix
            %   product (sums of interval products).
            a = ddma.Interval(a); b = ddma.Interval(b);
            if isscalar(a.lo) || isscalar(b.lo)
                r = mul(a, b);
                return
            end
            if ~ismatrix(a.lo) || ~ismatrix(b.lo) || size(a.lo, 2) ~= size(b.lo, 1)
                error('ddma:Interval', 'inner matrix dimensions must agree');
            end
            % (i, k, 1) .* (1, k, j) -> sum over k
            p = mul(a, ddma.Interval(permute(b.lo, [3 1 2]), permute(b.hi, [3 1 2])));
            r = ddma.Interval(permute(sum(p.lo, 2), [1 3 2]), permute(sum(p.hi, 2), [1 3 2]));
        end

        function r = mrdivide(a, b)
            %MRDIVIDE a / b for a scalar b.
            if ~isscalar(ddma.Interval(b).lo)
                error('ddma:Interval', 'only division by a scalar is supported (use ./)');
            end
            r = rdivide(a, b);
        end

        function r = power(a, p)
            %POWER a .^ p for a numeric scalar exponent p.
            if isa(p, 'ddma.Interval') || ~isscalar(p)
                error('ddma:Interval', 'only scalar numeric exponents are supported');
            end
            if ~isa(a, 'ddma.Interval'), a = ddma.Interval(a); end
            r = ipower(a, double(p));
        end

        function r = mpower(a, p)
            %MPOWER a ^ p for a scalar interval a.
            if ~isscalar(ddma.Interval(a).lo)
                error('ddma:Interval', 'matrix powers are not supported (use .^)');
            end
            r = power(a, p);
        end

        % ----------------------------------------------------------- elementary functions
        function r = sin(a)
            %SIN Minimal inclusion of sin.
            [l, h] = deal(sin(a.lo), sin(a.hi));
            lo = min(l, h); hi = max(l, h);
            hi(contains_point(a.lo, a.hi, pi / 2, 2 * pi)) = 1;
            lo(contains_point(a.lo, a.hi, -pi / 2, 2 * pi)) = -1;
            wide = ~isfinite(a.lo) | ~isfinite(a.hi) | (a.hi - a.lo >= 2 * pi);
            lo(wide) = -1; hi(wide) = 1;
            r = ddma.Interval(lo, hi);
        end

        function r = cos(a)
            %COS Minimal inclusion of cos.
            [l, h] = deal(cos(a.lo), cos(a.hi));
            lo = min(l, h); hi = max(l, h);
            hi(contains_point(a.lo, a.hi, 0, 2 * pi)) = 1;
            lo(contains_point(a.lo, a.hi, pi, 2 * pi)) = -1;
            wide = ~isfinite(a.lo) | ~isfinite(a.hi) | (a.hi - a.lo >= 2 * pi);
            lo(wide) = -1; hi(wide) = 1;
            r = ddma.Interval(lo, hi);
        end

        function r = tan(a)
            %TAN Inclusion of tan: unbounded when a pole pi/2 + k pi lies in the interval.
            tl = tan(a.lo); th = tan(a.hi);
            pole = contains_point(a.lo, a.hi, pi / 2, pi) | ~isfinite(a.lo) | ...
                ~isfinite(a.hi) | (tl > th) | (a.hi - a.lo >= pi);
            tl(pole) = -Inf; th(pole) = Inf;
            r = ddma.Interval(tl, th);
        end

        function r = atan(a)
            %ATAN Increasing.
            r = ddma.Interval(atan(a.lo), atan(a.hi));
        end

        function r = tanh(a)
            %TANH Increasing.
            r = ddma.Interval(tanh(a.lo), tanh(a.hi));
        end

        function r = exp(a)
            %EXP Increasing.
            r = ddma.Interval(exp(a.lo), exp(a.hi));
        end

        function r = log(a)
            %LOG Increasing on a nonnegative interval.
            if any(a.lo(:) < 0), error('ddma:Interval', 'log needs a nonnegative interval'); end
            r = ddma.Interval(log(a.lo), log(a.hi));
        end

        function r = sqrt(a)
            %SQRT Increasing on a nonnegative interval.
            if any(a.lo(:) < 0), error('ddma:Interval', 'sqrt needs a nonnegative interval'); end
            r = ddma.Interval(sqrt(a.lo), sqrt(a.hi));
        end

        function r = abs(a)
            %ABS Minimal inclusion of abs.
            lo = min(abs(a.lo), abs(a.hi));
            lo(a.lo <= 0 & a.hi >= 0) = 0;
            r = ddma.Interval(lo, max(abs(a.lo), abs(a.hi)));
        end

        function r = min(a, b, varargin)
            %MIN Element-wise min(a, b) of two arguments.
            if nargin ~= 2
                error('ddma:Interval', 'only the element-wise min(a, b) is supported');
            end
            a = ddma.Interval(a); b = ddma.Interval(b);
            r = ddma.Interval(min(a.lo, b.lo), min(a.hi, b.hi));
        end

        function r = max(a, b, varargin)
            %MAX Element-wise max(a, b) of two arguments.
            if nargin ~= 2
                error('ddma:Interval', 'only the element-wise max(a, b) is supported');
            end
            a = ddma.Interval(a); b = ddma.Interval(b);
            r = ddma.Interval(max(a.lo, b.lo), max(a.hi, b.hi));
        end

        % ------------------------------------------- no single answer: refuse to guess
        function r = lt(~, ~)
            %LT Refused: no single answer for intervals.
            r = refuse();
        end
        function r = le(~, ~)
            %LE Refused: no single answer for intervals.
            r = refuse();
        end
        function r = gt(~, ~)
            %GT Refused: no single answer for intervals.
            r = refuse();
        end
        function r = ge(~, ~)
            %GE Refused: no single answer for intervals.
            r = refuse();
        end
        function r = eq(~, ~)
            %EQ Refused: no single answer for intervals.
            r = refuse();
        end
        function r = ne(~, ~)
            %NE Refused: no single answer for intervals.
            r = refuse();
        end
        function r = logical(~)
            %LOGICAL Refused: no single answer for intervals.
            r = refuse();
        end
        function r = double(~) %#ok<STOUT>
            %DOUBLE Refused: an interval is not one number (read X.lo, X.hi).
            error('ddma:Interval', 'an interval is not a number: read its lo and hi');
        end
    end
end

% ----------------------------------------------------------------------- local functions

function r = refuse() %#ok<STOUT>
error('ddma:Interval', ['comparisons and truth values of intervals are not defined ' ...
      '(no single answer)']);
end

function r = join(fn, parts)
lo = cell(size(parts)); hi = lo;
for k = 1:numel(parts)
    p = parts{k};
    if isa(p, 'ddma.Interval')
        lo{k} = p.lo; hi{k} = p.hi;
    else
        lo{k} = double(p); hi{k} = double(p);
    end
end
r = ddma.Interval(fn(lo{:}), fn(hi{:}));
end

function r = mul(a, b)
p = cat(ndims(a.lo + b.lo) + 1, a.lo .* b.lo, a.lo .* b.hi, a.hi .* b.lo, a.hi .* b.hi);
% 0 * Inf is NaN: the product of a zero bound with an unbounded one contributes 0
p(isnan(p)) = 0;
d = ndims(p);
r = ddma.Interval(min(p, [], d), max(p, [], d));
end

function r = reciprocal(b)
lo = b.lo; hi = b.hi;
rlo = 1 ./ hi; rhi = 1 ./ lo;
rlo(hi == 0) = -Inf; rhi(lo == 0) = Inf;
bad = (lo < 0 & hi > 0) | (lo == 0 & hi == 0);
rlo(bad) = -Inf; rhi(bad) = Inf;
r = ddma.Interval(rlo, rhi);
end

function r = ipower(a, p)
if p == round(p)
    k = p;
    if k == 0
        r = ddma.Interval(ones(size(a.lo)));
        return
    end
    if k < 0
        r = reciprocal(ipower(a, -k));
        return
    end
    lk = a.lo .^ k; hk = a.hi .^ k;
    if mod(k, 2) == 1
        r = ddma.Interval(lk, hk);
        return
    end
    lo = min(lk, hk);
    lo(a.lo <= 0 & a.hi >= 0) = 0;   % even power: minimum 0 when the interval holds 0
    r = ddma.Interval(lo, max(lk, hk));
    return
end
if any(a.lo(:) < 0)
    error('ddma:Interval', 'a real exponent needs a nonnegative base interval');
end
x = a.lo .^ p; y = a.hi .^ p;   % increasing for p > 0, decreasing for p < 0
r = ddma.Interval(min(x, y), max(x, y));
end

function tf = contains_point(lo, hi, phase, period)
% whether [lo, hi] contains a point phase + k * period (k integer)
k = ceil((lo - phase) / period);
tf = phase + k * period <= hi;
end
