function rc = refine(ctrl, a)
%REFINE Refine a controller for a.abstract to one for a.concrete (roadmap M1.1b).
%   rc = ddma.refine(allowed, a) with allowed the matrix from ddma.safety / ddma.reach_avoid
%   (allowed(q, p): input cell p allowed at state cell q), or a struct with a handle
%   allowed_inputs(x_a) (the allowed abstract inputs at x_a), and a = ddma.as_abstraction(..)
%   or any abstraction record with a relation.
%
%   Refused (error) when a has no relation, or its kind does not transfer controllers for
%   its value of left (a lower abstraction only transfers the negative answer); refused as
%   not implemented for kinds with no refinement rule and for epsilon > 0. A registered kind
%   brings its own rule as a handle field refine(ctrl, a) (ddma.register_relation_kind);
%   alternating simulation is built in.
%   With a functional witness (a handle abstract_state) the refined controller is static;
%   otherwise it carries the abstract state (Tabuada 2009, Sec. 8.2: S_cont x_F S_abs).
%
%   Needs equal outputs; abstract inputs the controller allows but a.abstract does not
%   enable are dropped (Tabuada 2009, Def. 6.1).
%
%   rc fields: type 'refined_controller', static, abstraction, guarantee (claim
%   'closed_loop_simulated', Tabuada 2009, Prop. 8.7, Prop. 6.3, Prop. 4.9 (R-0004); when
%   static through ddma's cells (witness cell_membership, interface cell_inputs on the grids
%   of a.abstract, the T_symb of ddma.as_abstraction, and a guarantee of thesis Thm. 3,
%   R-0002, in a.guarantees) the proof of thesis Thm. 3 covers every u in the half-open
%   cell U_p [elementary]; static otherwise: new, unproven (R-0013)), and handles
%     m = rc.start(x)                 first memory: a related abstract initial state
%                                     ([] when static)
%     [u, ua] = rc.choose(x, m, pick) concrete input and the abstract input it answers
%                                     ([] outside the domain); pick 'center' or 'random'
%     m = rc.update(m, ua, xnext)     next memory ([] when static)
%   Static: rc.choose(x, [], 'center') equals ddma.controller_input(A, allowed, x).
%   Python ddma.core.refine.
TAB = 'tabuada2009verification';
r = a.relation;
if isempty(r), error('ddma:refine', 'the abstraction states no relation, so no controller refines'); end
t = transfers(r);
if ~any(strcmp(t, 'control'))
    error('ddma:refine', ['a ''%s'' relation with left=''%s'' does not transfer controllers; ' ...
        'a lower abstraction only transfers the negative answer'], r.kind, r.left);
end
k = ddma.relation_kind(r.kind);
if isfield(k, 'refine') && isa(k.refine, 'function_handle')
    rc = k.refine(ctrl, a);  % the kind's own rule (Python RelationKind.refine)
    return
end
if ~strcmp(r.kind, 'alternating_simulation')
    error('ddma:refine', 'no refinement rule for ''%s'' yet (not implemented)', r.kind);
end
if ~ddma.internal.precision_exact(r.precision)
    error('ddma:refine', 'approximate refinement (Tabuada 2009, Sec. 11.3) is not implemented');
end
if isempty(r.output_match) || ~strcmp(r.output_match.name, 'equal')
    error('ddma:refine', 'refinement needs equal outputs (Tabuada 2009, Def. 4.19): not implemented');
end
if isempty(r.witness) || isempty(r.interface)
    error('ddma:refine', 'refinement needs the relation''s witness and interface');
end
if (isnumeric(ctrl) || islogical(ctrl)) && ~isempty(ctrl)
    M = logical(ctrl);
    if isfield(a.abstract.state_space, 'n') && size(M, 1) ~= a.abstract.state_space.n
        error('ddma:refine', 'the allowed matrix has %d rows, the abstraction %d states', ...
            size(M, 1), a.abstract.state_space.n);
    end
    raw = @(q) find(M(q, :));
elseif isstruct(ctrl) && isfield(ctrl, 'lazy') && isfield(ctrl, 'domain')
    % lazy abstraction (ddma.safety): input p is allowed at q when every successor is in
    % the domain, as in ddma.controller_input
    if ~isfield(a.abstract, 'successors')
        error('ddma:refine', 'a lazy controller needs the abstract successors');
    end
    if numel(ctrl.domain) ~= a.abstract.state_space.n
        error('ddma:refine', 'the controller was synthesised on another abstraction');
    end
    T = a.abstract; dom = ctrl.domain;
    raw = @(q) lazy_allowed(T, dom, q);
elseif isstruct(ctrl) && isfield(ctrl, 'allowed_inputs')
    raw = ctrl.allowed_inputs;
else
    error('ddma:refine', 'ctrl must be an allowed matrix or a struct with allowed_inputs');
end
% only enabled abstract inputs (feedback composability, Tabuada 2009, Def. 6.1)
if isfield(a.abstract, 'enabled')
    en = a.abstract.enabled;
    allowed = @(q) only_enabled(raw(q), en(q));
else
    allowed = raw;
end
static = isfield(r.witness, 'abstract_state');
src = {ddma.citation(TAB, 'Prop. 8.7, Sec. 8.2'), ddma.citation(TAB, 'Def. 6.1, Prop. 6.3'), ...
       ddma.citation(TAB, 'Prop. 4.9')};
cells = static && ddma_cells(a, r);
if cells
    g = ddma.guarantee(ddma.claim('closed_loop_simulated'), 'sources', ...
        [src, {ddma.citation('makdesi2023thesis', 'Thm. 3 and its proof')}], ...
        'depends_on', a.guarantees, 'results', {'R-0002', 'R-0004'}, 'note', ...
        ['static refinement through ddma''s cells: the proof of thesis Thm. 3 holds for ' ...
         'every u in U_p, so every input of an allowed input cell is enabled and its ' ...
         'successors lie in cells of Delta_symb(q, p), and the copy of T_a is always in ' ...
         'state q(x_c) [elementary]; behaviours transfer by Prop. 4.9; maximal behaviours ' ...
         'also need a non-blocking abstract closed loop']);
elseif static
    g = ddma.guarantee(ddma.claim('closed_loop_simulated'), 'sources', src, ...
        'status', 'new_unproven', 'depends_on', a.guarantees, 'results', ...
        {'R-0004', 'R-0013'}, 'note', ...
        ['static refinement through a functional witness h: new, unproven (R-0013); needs ' ...
         'every input the interface returns to answer u_a at (x_c, h(x_c)) (true for ' ...
         'CellInputs by the proof of thesis Thm. 3); behaviours transfer by Prop. 4.9; ' ...
         'maximal behaviours also need a non-blocking abstract closed loop']);
else
    if ~isfield(a.abstract, 'successors')
        error('ddma:refine', 'a dynamic refinement needs abstract successors (finite dynamics)');
    end
    g = ddma.guarantee(ddma.claim('closed_loop_simulated'), 'sources', src, ...
        'depends_on', a.guarantees, 'results', {'R-0004'}, 'note', ['refined controller S_cont x_F S_abs of ' ...
        'Tabuada 2009, Sec. 8.2: the memoryless abstract controller is a system on X_a, ' ...
        'restricted to enabled inputs; choosing one related successor only removes runs, ' ...
        'and simulation is a pre-order; behaviours transfer by Prop. 4.9; maximal ' ...
        'behaviours also need a non-blocking abstract closed loop']);
end
rc = struct('type', 'refined_controller', 'static', static, 'abstraction', a, 'guarantee', g);
rc.allowed_inputs = allowed;
rc.start = @(x) start_memory(r, a, allowed, static, x);
rc.choose = @(x, m, pick) choose(r, allowed, static, x, m, pick);
rc.update = @(m, ua, xn) update_memory(r, a, allowed, static, m, ua, xn);
end

function t = transfers(r)
k = ddma.relation_kind(r.kind);
t = side(k, r.left);
if r.two_sided
    if strcmp(r.left, 'abstract'), o = 'concrete'; else, o = 'abstract'; end
    t = [t, side(k, o)];
end
end

function t = side(k, s)
t = {};
if isfield(k.transfers, s) && iscell(k.transfers.(s)), t = k.transfers.(s)(:)'; end
end

function m = start_memory(r, a, allowed, static, x)
m = [];
if static, return, end
cand = 1:a.abstract.state_space.n;
init = a.abstract.initial;
if isstruct(init) && isfield(init, 'contains')
    cand = cand(arrayfun(@(c) init.contains(c), cand));
elseif isstruct(init) && strcmp(init.type, 'index_set')
    cand = cand(cand <= init.n);
end
m = pick_state(r.witness, allowed, x, cand);
end

function ps = lazy_allowed(T, dom, q)
ps = [];
if ~dom(q), return, end
en = T.enabled(q);
for p = en(:)'
    if all(dom(T.successors(q, p))), ps(end + 1) = p; end %#ok<AGROW>
end
end

function p = only_enabled(p, en)
p = p(ismember(p, en));
end

function xa = pick_state(w, allowed, x, cand)
xa = [];
for c = cand(:)'
    if w.contains(x, c)
        if isempty(xa), xa = c; end
        if ~isempty(allowed(c)), xa = c; return, end
    end
end
end

function [u, ua] = choose(r, allowed, static, x, m, pick)
u = []; ua = [];
if nargin < 6 || isempty(pick), pick = 'center'; end
if isnumeric(x) && iscolumn(x) && numel(x) > 1, x = x'; end
if static
    xa = ddma.internal.witness_image(r.witness, x);
else
    xa = m;
end
if isempty(xa), return, end
ps = allowed(xa);
if isempty(ps), return, end
switch pick
    case 'center', k = 1;
    case 'random', k = ddma.internal.rand_int(1, numel(ps));
    otherwise, error('ddma:refine', 'pick must be ''center'' or ''random''');
end
ua = ps(k);
ans_ = r.interface.concrete_inputs(x, xa, ua);
if isstruct(ans_) && isfield(ans_, 'type') && strcmp(ans_.type, 'box')
    if strcmp(pick, 'random'), u = ans_.sample(1); else, u = 0.5 * (ans_.lo + ans_.hi); end
elseif isstruct(ans_) && isfield(ans_, 'type') && strcmp(ans_.type, 'finite_set') && ...
        ~strcmp(pick, 'random')
    u = ans_.points(1, :);   % finite set of points (M1.3): its first point
elseif isstruct(ans_) && isfield(ans_, 'sample') && strcmp(pick, 'random')
    u = ans_.sample(1);
elseif isstruct(ans_)
    error('ddma:refine', 'pick ''center'' needs a box answer; use ''random''');
else
    u = ans_;
end
end

function m = update_memory(r, a, allowed, static, m, ua, xn)
if static, m = []; return, end
m = pick_state(r.witness, allowed, xn, a.abstract.successors(m, ua));
if isempty(m)
    error('ddma:refine', ['no abstract successor is related to the measured concrete ' ...
        'state: the relation does not hold here (a counterexample to condition 3)']);
end
end

function ok = ddma_cells(a, r)
% ddma's own cells as thesis Thm. 3 builds them (Python refinement._ddma_cells): cell witness
% and cell inputs on the grids of T_symb, and the relation guarantee of thesis Thm. 3
% (R-0002) in the chain. A hand-asserted alternating simulation only gives some answering
% input (Tabuada 2009, Def. 4.19), so it falls back to R-0013.
ok = false;
if ~strcmp(r.witness.name, 'cell_membership') || isempty(r.interface) || ...
        ~strcmp(r.interface.name, 'cell_inputs') || ~isfield(a.abstract, 'class') || ...
        ~strcmp(a.abstract.class, 'GridFiniteSystem')
    return
end
if ~isfield(a.abstract, 'state_space') || ~isfield(a.abstract, 'input_space') || ...
        prod(r.witness.shape) ~= a.abstract.state_space.n || ...
        prod(r.interface.shape) ~= a.abstract.input_space.n
    return
end
for k = 1:numel(a.guarantees)
    G = ddma.internal.guarantee_chain(a.guarantees{k});
    for j = 1:numel(G)
        g = G{j};
        if ~strcmp(g.claim.kind, 'relation_holds') || ~any(strcmp(g.results, 'R-0002'))
            continue
        end
        for s = 1:numel(g.sources)
            c = g.sources{s};
            if strcmp(c.key, 'makdesi2023thesis') && strncmp(c.location, 'Thm. 3', 6)
                ok = true;
                return
            end
        end
    end
end
end
