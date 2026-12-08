function m = output_match(name, norm_name)
%OUTPUT_MATCH Condition (ii) of a relation (roadmap M1.1).
%   ddma.output_match('equal'): H_c(x_c) = H_a(x_a) (thesis Def. 10, 11); Python
%   ddma.core.Equal.
%   ddma.output_match('distance', norm) ('inf' default, or '2'): the outputs are within the
%   precision of each other, |y_c,i - y_a,i| <= epsilon_i per output when epsilon is a
%   vector (Tran et al. 2017, Def. 3), ||y_c - y_a|| <= epsilon in the norm when it is a
%   scalar (Tabuada 2009, Def. 9.2, 9.5); Python ddma.core.Distance.
%   Handle matches(yl, yr[, precision]).
switch name
    case 'equal'
        m = struct('type', 'output_match', 'name', name);
        m.matches = @(yl, yr, varargin) isequal(yl, yr);
    case 'distance'
        if nargin < 2, norm_name = 'inf'; end
        if ~any(strcmp(norm_name, {'inf', '2'}))
            error('ddma:output_match', 'norm must be ''inf'' or ''2''');
        end
        m = struct('type', 'output_match', 'name', name, 'norm', norm_name);
        m.matches = @(yl, yr, varargin) distance_match(norm_name, yl, yr, varargin{:});
    otherwise
        error('ddma:output_match', 'unknown output match ''%s''', name);
end
end

function tf = distance_match(nm, yl, yr, p)
d = double(yl(:)) - double(yr(:));
eps = 0;
if nargin >= 4 && ~isempty(p), eps = p.epsilon; end
if ~isscalar(eps)
    if numel(eps) ~= numel(d)
        error('ddma:output_match', 'epsilon has %d entries, the outputs %d', numel(eps), numel(d));
    end
    tf = all(abs(d) <= eps(:));
    return
end
if strcmp(nm, 'inf'), sz = max([abs(d); 0]); else, sz = norm(d); end
tf = sz <= eps;
end
