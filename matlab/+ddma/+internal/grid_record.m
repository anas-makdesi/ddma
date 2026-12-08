function a = grid_record(A, sys)
%GRID_RECORD The record view of a grid abstraction (internal; Python GridAbstraction.as_abstraction).
%   a = grid_record(A, sys) for a grid struct A of ddma.build_symbolic_abstraction,
%   ddma.build_growth_bound_abstraction, ddma.build_mixed_monotone_abstraction or
%   ddma.build_jacobian_bound_abstraction: ddma.abstraction_record(concrete, T_a, R, {g},
%   method) with R the feedback refinement relation {(x, q) : x in X_q} (Reissig et al.
%   2017, Def. V.2; concrete on the left, abstract input p answered by the input point u_p,
%   no output condition) and g = A.guarantee. Nothing is recomputed.
%   sys: the concrete discrete-time system record (the sampled system for a sampled ODE);
%   default ([]) a ddma.system_record on the enabling box A.domain (the grid's box when it
%   misses the grid) with the input points as
%   its finite input set and the abstraction's time domain. Its state space must be that
%   box (else error): pairs are enabled when their successor box lies in it, so a smaller
%   state space breaks condition (i) of Def. V.2 and a larger one makes R not strict. A
%   continuous-time record is refused (pass its sampled system). The concrete side is the
%   system restricted to the box and to the input points, which still is a feedback
%   refinement [elementary]: see the Python docstring of GridAbstraction.as_abstraction.
if nargin < 2, sys = []; end
dom = A.domain;
if isempty(dom)   % the enabling box misses the grid (every pair disabled): the grid's box
    dom = ddma.box(cellfun(@(e) e(1), A.Xedges(:))', cellfun(@(e) e(end), A.Xedges(:))');
end
if isempty(sys)
    sys = ddma.system_record('state_space', dom, 'input_space', ddma.finite_set(A.Upoints), ...
        'time', A.time, 'name', 'T_sys');
else
    if ~isstruct(sys) || ~isfield(sys, 'state_space') || ~isfield(sys, 'input_space')
        error('ddma:as_abstraction', 'sys must be a system record (state_space, input_space)');
    end
    if isfield(sys, 'time') && isstruct(sys.time) && strcmp(sys.time.type, 'continuous_time')
        error('ddma:as_abstraction', ['the grid abstraction is related to the sampled ' ...
              'system: pass a discrete-time record']);
    end
    mine = A.time.period;
    theirs = [];
    if isfield(sys, 'time') && isstruct(sys.time) && isfield(sys.time, 'period')
        theirs = sys.time.period;
    end
    if ~isempty(mine) && ~isempty(theirs) && ...
        abs(double(mine) - double(theirs)) > 1e-12 * max(1, abs(double(mine)))
        error('ddma:as_abstraction', ['the system''s sampling period %g is not the ' ...
              'abstraction''s period %g'], theirs, mine);
    end
    X1 = sys.state_space;
    if ~isstruct(X1) || ~isfield(X1, 'lo') || ~isequal(X1.lo(:)', dom.lo) || ...
            ~isequal(X1.hi(:)', dom.hi)
        error('ddma:as_abstraction', ['the concrete state space must be the box on which ' ...
              'pairs are enabled (%s, %s): pairs are enabled when their successor box lies ' ...
              'in it, so a smaller state space breaks condition (i) of Def. V.2'], ...
              mat2str(dom.lo), mat2str(dom.hi));
    end
end
nQ = prod(A.shapeX); nP = size(A.Upoints, 1);
T = ddma.system_record('state_space', ddma.index_set(nQ), 'input_space', ddma.index_set(nP), ...
    'time', A.time, 'name', 'T_symb', 'class', 'GridFiniteSystem');
T.enabled = @(q) ddma.internal.grid_dynamics(A, 'enabled', q);
T.successors = @(q, p) ddma.internal.grid_dynamics(A, 'successors', q, p);
R = ddma.relation('feedback_refinement', 'concrete', ...
    'witness', ddma.witness('cell_membership', A.Xedges), ...
    'interface', ddma.interface('cell_inputs', ddma.point_partition(A.Upoints)));
g = A.guarantee;
m = ddma.method_record(A.method_name, g.sources, A.method_parameters);
a = ddma.abstraction_record(sys, T, R, {g}, m);
end
