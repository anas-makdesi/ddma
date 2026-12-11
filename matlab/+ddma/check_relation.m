function rep = check_relation(a, sim, varargin)
%CHECK_RELATION Try to refute the relation of an abstraction by sampling (roadmap M1.1b).
%   rep = ddma.check_relation(a, sim, 'n', 100, 'states', [], 'abstract_inputs', [],
%   'concrete_inputs', 1, 'successors', 1, 'max_counterexamples', 10)
%   sim(x_c, u_c) returns one concrete successor ([] when u_c is not enabled at x_c).
%   Concrete states: the rows of 'states', or n uniform samples of a.concrete.state_space.
%   Plays the output condition, and condition (iii) of alternating simulation (abstraction
%   on the left: the interface's answers to each enabled abstract input, centre first, then
%   uniform samples; every successor must be related to a successor of x_a) or of simulation
%   (concrete on the left, with the initial-state start condition). It can refute a
%   relation, never prove one; for alternating simulation only the interface's answers are
%   played, so 'refuted' refutes the relation together with its interface. a.abstract needs
%   the handles enabled and successors (ddma.as_abstraction gives them). 'abstract_inputs'
%   = [] plays all enabled inputs. A registered kind brings its own falsifier as a field
%   play.(left), a handle rep = play(a, sim, opts) (ddma.register_relation_kind).
%   rep: kind, left, n_pairs, n_moves, skipped, n_violations (output, start, move,
%   not_enabled), counterexamples (struct array), refuted. Python ddma.core.check_relation.
d = struct('n', 100, 'states', [], 'abstract_inputs', [], 'concrete_inputs', 1, ...
           'successors', 1, 'max_counterexamples', 10);
o = ddma.internal.name_values(d, varargin);
r = a.relation;
if isempty(r), error('ddma:check_relation', 'the abstraction states no relation to check'); end
k = ddma.relation_kind(r.kind);
if isfield(k, 'play') && isstruct(k.play) && isfield(k.play, r.left)
    rep = k.play.(r.left)(a, sim, o);  % the kind's own falsifier (Python RelationKind.play)
    return
end
played = (strcmp(r.kind, 'alternating_simulation') && strcmp(r.left, 'abstract')) || ...
         (strcmp(r.kind, 'simulation') && strcmp(r.left, 'concrete'));
if ~played
    error('ddma:check_relation', 'no falsifier for ''%s'' with left=''%s'' yet', r.kind, r.left);
end
if isempty(r.witness), error('ddma:check_relation', 'the relation has no witness'); end
if ~ddma.internal.precision_exact(r.precision)
    error('ddma:check_relation', 'approximate relations are not played yet');
end
C = a.concrete; T = a.abstract;
if ~isfield(T, 'enabled') || ~isfield(T, 'successors')
    error('ddma:check_relation', 'the abstract system needs finite dynamics (enabled, successors)');
end
w = r.witness;
functional = isfield(w, 'abstract_state');
cand = [];
if ~functional, cand = 1:T.state_space.n; end
X = o.states;
if isempty(X), X = C.state_space.sample(o.n); end
rep = struct('kind', r.kind, 'left', r.left, 'n_pairs', 0, 'n_moves', 0, 'skipped', 0, ...
    'n_violations', struct('output', 0, 'start', 0, 'move', 0, 'not_enabled', 0));
cx = {};
    function violate(cond, x, xa, ua, uc, xn)
        rep.n_violations.(cond) = rep.n_violations.(cond) + 1;
        if numel(cx) < o.max_counterexamples
            cx{end + 1} = struct('condition', cond, 'x_c', x, 'x_a', xa, 'u_a', ua, ...
                'u_c', uc, 'x_c_next', xn);
        end
    end
if strcmp(r.kind, 'simulation')
    if isempty(o.states), X0 = C.initial.sample(o.n); else, X0 = X(C.initial.contains(X), :); end
    for i = 1:size(X0, 1)
        rel = related(w, functional, X0(i, :), cand);
        if functional, ok0 = ~isempty(rel) && in_set(T.initial, rel);
        else, ok0 = any(arrayfun(@(xa) in_set(T.initial, xa), rel)); end
        if ~ok0
            xa0 = []; if ~isempty(rel), xa0 = rel(1, :); end
            violate('start', X0(i, :), xa0, [], [], []);
        end
    end
end
for i = 1:size(X, 1)
    x = X(i, :);
    rel = related(w, functional, x, cand);
    if isempty(rel), rep.skipped = rep.skipped + 1; continue, end
    if functional, xa = rel; else, xa = rel(ddma.internal.rand_int(1, numel(rel))); end
    rep.n_pairs = rep.n_pairs + 1;
    if ~isempty(r.output_match) && ~isequal(C.output(x), T.output(xa))
        violate('output', x, xa, [], [], []);
    end
    en = T.enabled(xa);
    if strcmp(r.kind, 'alternating_simulation')
        if ~isempty(o.abstract_inputs) && o.abstract_inputs < numel(en)
            idx = randperm(numel(en)); en = sort(en(idx(1:o.abstract_inputs)));
        end
        for ua = en(:)'
            U = inputs(r.interface.concrete_inputs(x, xa, ua), o.concrete_inputs);
            for j = 1:size(U, 1)
                for s = 1:o.successors
                    xn = sim(x, U(j, :));
                    if iscolumn(xn) && numel(xn) > 1, xn = xn'; end
                    rep.n_moves = rep.n_moves + 1;
                    if isempty(xn)
                        violate('not_enabled', x, xa, ua, U(j, :), []); break
                    end
                    if ~related_next(w, functional, T, xn, xa, ua)
                        violate('move', x, xa, ua, U(j, :), xn);
                    end
                end
            end
        end
    else
        U = C.input_space.sample(o.concrete_inputs);
        for j = 1:size(U, 1)
            for s = 1:o.successors
                xn = sim(x, U(j, :));
                if isempty(xn), break, end
                if iscolumn(xn) && numel(xn) > 1, xn = xn'; end
                rep.n_moves = rep.n_moves + 1;
                if ~related_next(w, functional, T, xn, xa, en)
                    violate('move', x, xa, [], U(j, :), xn);
                end
            end
        end
    end
end
rep.counterexamples = [cx{:}];
v = rep.n_violations;
rep.refuted = (v.output + v.start + v.move + v.not_enabled) > 0;
end

function rel = related(w, functional, x, cand)
if functional
    rel = ddma.internal.witness_image(w, x);
else
    rel = cand(arrayfun(@(c) w.contains(x, c), cand));
end
end

function tf = related_next(w, functional, T, xn, xa, uas)
tf = false;
for ua = uas(:)'
    succ = T.successors(xa, ua);
    if isvector(succ) && ~isempty(succ) && (isempty(xa) || isscalar(xa)), succ = succ(:); end
    if functional
        q = ddma.internal.witness_image(w, xn);
        tf = false;
        if ~isempty(q)
            for k = 1:size(succ, 1), tf = tf || isequal(succ(k, :), q); end
        end
    else
        tf = any(arrayfun(@(k) w.contains(xn, succ(k, :)), 1:size(succ, 1)));
    end
    if tf, return, end
end
end

function U = inputs(ans_, k)
if isstruct(ans_) && isfield(ans_, 'type') && strcmp(ans_.type, 'box')
    U = 0.5 * (ans_.lo + ans_.hi);
    if k > 1, U = [U; ans_.sample(k - 1)]; end
elseif isstruct(ans_) && isfield(ans_, 'type') && strcmp(ans_.type, 'finite_set') && ...
        size(ans_.points, 1) <= k
    U = ans_.points;   % a few points (M1.3): all of them
elseif isstruct(ans_) && isfield(ans_, 'sample')
    U = ans_.sample(k);
else
    U = ans_;
end
end

function tf = in_set(S, xa)
if isfield(S, 'contains'), tf = S.contains(xa);
elseif strcmp(S.type, 'index_set'), tf = xa >= 1 && xa <= S.n;
else, tf = true;
end
end
