function a = embedding_record(E, concrete)
%EMBEDDING_RECORD The abstraction record from a concrete system to an embedding (internal).
%   a = ddma.internal.embedding_record(E, concrete), called by ddma.as_abstraction(E,
%   concrete). concrete: a system record with the identity output map, output (= state)
%   space E.X and the same time domain. The relation: the embedding is alternatingly
%   simulated by the concrete system, T_emb <=_AS T_c, with output inclusion, witness
%   box_membership and interface input_box (Makdesi et al., IFAC 2026, Def. 1, Def. 3,
%   Prop. 1). With a disturbance set or in continuous time (sampled at tau, inputs held
%   constant) the relation is new, reviewed (R-0034; in continuous time it assumes f
%   locally Lipschitz). Python EmbeddingSystem.as_abstraction.
EMB = 'makdesi2026embeddings';
if ~isfield(concrete, 'output_name') || ~strcmp(concrete.output_name, 'identity_output')
    error('ddma:as_abstraction', ...
          'the embedding bounds states: the concrete output map must be H(x) = x');
end
if isempty(E.X) || ~same_box(E.X, concrete.output_space)
    error('ddma:as_abstraction', ['the embedding''s X must equal the concrete output ' ...
          '(= state) space; build the embedding with X = the concrete state space']);
end
cct = isstruct(concrete.time) && strcmp(concrete.time.type, 'continuous_time');
if cct ~= E.continuous
    error('ddma:as_abstraction', ...
          'concrete system and embedding must both be continuous or discrete');
end
check_covers(E, concrete);
rel = ddma.relation('alternating_simulation', 'abstract', 'output_match', ...
    ddma.output_match('inclusion'), 'witness', ddma.witness('box_membership', E.n_x), ...
    'interface', ddma.interface('input_box', E.n_u));
ad = E.inclusion.additive_disturbance;
disturbed = ~isempty(ad) && any(ad{2}(:) > ad{1}(:));
new = E.n_w > 0 || disturbed || E.continuous;
rel_src = ddma.citation(EMB, 'Def. 1, Def. 3, Prop. 1 (alternating simulation)');
src = {rel_src, E.inclusion.source};
if E.continuous
    src = [src, {ddma.citation('jafarpour2024interaction', ...
        'eq. (13), Prop. 5 (reachability via embedding systems)'), ...
        ddma.citation('harapanahalli2024immrax', 'eq. (2), Prop. 9')}];
end
if new
    ids = {'R-0034'};
    note = ['IFAC 2026 Prop. 1 is stated in discrete time without disturbance; with a ' ...
        'disturbance set or for the sampled continuous-time embedding the relation is new, ' ...
        'reviewed (R-0034)'];
else
    ids = {};
    note = 'IFAC 2026 Def. 1, Def. 3, Prop. 1: inclusion property gives the relation';
end
g = ddma.guarantee(ddma.claim('relation_holds', 'relation', rel.kind, 'left', rel.left), ...
    'assumptions', E.assumptions, 'sources', src, 'results', ids, 'note', note);
if E.continuous, tm = 'continuous'; else, tm = 'discrete'; end
m = ddma.method_record('ddma.embedding', {rel_src, E.inclusion.source}, ...
    struct('inclusion', E.inclusion.name, 'time', tm, 'tau', E.tau));
a = ddma.abstraction_record(concrete, E, rel, {g}, m);
end

function tf = same_box(a, b)
tf = isstruct(b) && isfield(b, 'lo') && isfield(b, 'hi') && isequal(a.lo(:), b.lo(:)) && ...
     isequal(a.hi(:), b.hi(:));
end

function check_covers(E, concrete)
% refuse an abstraction whose disturbance box misses part of the concrete disturbance set,
% whose input box leaves the concrete inputs, or whose period differs (Python _check_covers)
sup = [];
if isfield(concrete, 'disturbance') && ~isempty(concrete.disturbance)
    dist = concrete.disturbance;
    if isfield(dist, 'support'), sup = dist.support; else, sup = dist; end
    if isempty(sup) || ~isstruct(sup) || ~isfield(sup, 'lo')
        error('ddma:as_abstraction', ...
              'the concrete disturbance needs a box support to compare with W');
    end
end
ad = E.inclusion.additive_disturbance;
if ~isempty(sup) && ~isempty(sup.lo) && ~isempty(ad) && ~E.n_w
    % the image adds the box [w_lo, w_hi] to f(x, u): the concrete system must be
    % x+ = f(x, u) + w with w in a subset of it
    wl = ad{1}(:)'; wh = ad{2}(:)';
    if numel(wl) ~= numel(sup.lo) || any(wl > sup.lo(:)') || any(wh < sup.hi(:)')
        error('ddma:as_abstraction', 'the image''s disturbance box must contain the concrete one');
    end
elseif ~isempty(sup) && ~isempty(sup.lo)
    if isempty(E.W) || any(E.W.lo > sup.lo(:)') || any(E.W.hi < sup.hi(:)')
        error('ddma:as_abstraction', 'the embedding''s W must contain the concrete disturbance set');
    end
elseif E.n_w && (any(E.W.lo > 0) || any(E.W.hi < 0))
    error('ddma:as_abstraction', 'the concrete system has no disturbance: W must contain 0');
end
if E.n_u
    cin = concrete.input_space;
    if isstruct(cin) && isfield(cin, 'lo')
        if isempty(E.U) && all(isfinite(cin.lo))
            error('ddma:as_abstraction', 'give the embedding U (within the concrete input space)');
        end
        if ~isempty(E.U) && (any(E.U.lo < cin.lo(:)') || any(E.U.hi > cin.hi(:)'))
            error('ddma:as_abstraction', 'the embedding''s U must lie in the concrete input space');
        end
    end
end
if ~E.continuous && isfield(concrete.time, 'period')
    p = concrete.time.period;
    if ~isempty(p) && ~isempty(E.tau) && abs(p - E.tau) > 1e-8 + 1e-5 * abs(E.tau)   % np.isclose
        error('ddma:as_abstraction', 'the embedding''s tau differs from the concrete period');
    end
end
end
