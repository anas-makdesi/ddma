function m = output_match(name, norm_name)
%OUTPUT_MATCH Condition (ii) of a relation (roadmap M1.1).
%   ddma.output_match('equal'): H_c(x_c) = H_a(x_a) (thesis Def. 10, 11); Python
%   ddma.core.Equal.
%   ddma.output_match('distance', d): the outputs are within the precision of each other,
%   |y_c,i - y_a,i| <= epsilon_i per output when epsilon is a vector (Tran et al. 2017,
%   Def. 3), rho(y_c, y_a) <= epsilon in the distance rho when it is a scalar (Tabuada 2009,
%   Def. 9.2, 9.5, 9.6). d is a ddma.metric struct, or the short form of a p-norm: 'inf'
%   (default), '2', '1' or a number p >= 1; Python ddma.core.Distance.
%   ddma.output_match('deviation'): H_c(x_c) - H_a(x_a) lies in the error range
%   (ddma.deviation_range) of the precision (R-0036, R-0038); Python ddma.core.Deviation.
%   matches takes the concrete output first.
%   ddma.output_match('at_step', inner): outputs are {k, y}; equal steps and inner matches
%   y with the precision at step k (ddma.per_step); Python ddma.core.AtStep.
%   ddma.output_match('inclusion'): the concrete output (a point) lies in the abstract output
%   (a box), H_c(x_c) in H_a(x_a) (Makdesi et al., IFAC 2026, Def. 1, condition (2)); needs
%   epsilon = 0 and an abstract output space ddma.box_subsets of the concrete one. Its
%   matches takes (y_concrete, y_abstract), the concrete point first whatever the relation's
%   left side, with y_abstract a ddma.box or a {lo, hi} pair (as Python
%   ddma.core.OutputInclusion.matches).
%   Handle matches(yl, yr[, precision]).
switch name
    case 'equal'
        m = struct('type', 'output_match', 'name', name);
        m.matches = @(yl, yr, varargin) isequal(yl, yr);
    case 'distance'
        if nargin < 2, norm_name = 'inf'; end
        if isstruct(norm_name), d = norm_name; else, d = ddma.metric('norm', norm_name); end
        m = struct('type', 'output_match', 'name', name, 'metric', d);
        if strcmp(d.name, 'norm') && (isequal(d.p, 'inf') || isequal(d.p, 1) || isequal(d.p, 2))
            if ischar(d.p), m.norm = d.p; else, m.norm = sprintf('%d', d.p); end
        end
        m.matches = @(yl, yr, varargin) distance_match(d, yl, yr, varargin{:});
    case 'deviation'
        m = struct('type', 'output_match', 'name', name);
        m.matches = @(yc, ya, varargin) deviation_match(yc, ya, varargin{:});
    case 'at_step'
        inner = norm_name;
        if strcmp(inner.name, 'at_step')
            error('ddma:output_match', 'at_step inside at_step: one step counter is enough');
        end
        m = struct('type', 'output_match', 'name', name, 'inner', inner);
        m.matches = @(yc, ya, varargin) at_step_match(inner, yc, ya, varargin{:});
    case 'inclusion'
        m = struct('type', 'output_match', 'name', name);
        m.matches = @(yc, ya, varargin) inclusion_match(yc, ya);
    otherwise
        error('ddma:output_match', 'unknown output match ''%s''', name);
end
end

function tf = distance_match(d, yl, yr, p)
eps = 0;
if nargin >= 4 && ~isempty(p), eps = p.epsilon; end
if isstruct(eps)
    error('ddma:output_match', ['a distance takes a scalar or vector epsilon; use ' ...
          '''deviation'' for an error range and ''at_step'' for a per-step precision']);
end
if ~isscalar(eps)
    if ~strcmp(d.name, 'norm')
        error('ddma:output_match', 'a vector epsilon is a per-output bound: use the default norm');
    end
    dd = double(yl(:)) - double(yr(:));
    if numel(eps) ~= numel(dd)
        error('ddma:output_match', 'epsilon has %d entries, the outputs %d', numel(eps), numel(dd));
    end
    tf = all(abs(dd) <= eps(:));
    return
end
tf = d.distance(yl, yr) <= eps;
end

function tf = deviation_match(yc, ya, p)
if nargin < 3 || ~isstruct(p.epsilon) || ~strcmp(p.epsilon.type, 'error_range')
    error('ddma:output_match', 'a deviation needs an error range precision (at this step)');
end
dd = double(yc(:)') - double(ya(:)');
r = p.epsilon;
if numel(dd) ~= numel(r.lo)
    error('ddma:output_match', 'the range has %d outputs, the deviation %d', numel(r.lo), numel(dd));
end
tf = all(r.lo <= dd) && all(dd <= r.hi);
end

function tf = at_step_match(inner, yc, ya, p)
if yc{1} ~= ya{1}, tf = false; return, end
if nargin < 4, p = ddma.precision(); end
if isstruct(p.epsilon) && strcmp(p.epsilon.type, 'per_step')
    p = ddma.precision(p.epsilon.values{yc{1} + 1}, p.delta);
end
tf = inner.matches(yc{2}, ya{2}, p);
end

function tf = inclusion_match(yc, ya)
if iscell(ya), lo = ya{1}(:)'; hi = ya{2}(:)'; else, lo = ya.lo(:)'; hi = ya.hi(:)'; end
y = double(yc(:)');
tf = all(lo <= y) && all(y <= hi);
end
