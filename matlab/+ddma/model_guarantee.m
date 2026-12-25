function g = model_guarantee(S, varargin)
%MODEL_GUARANTEE What a model is worth (roadmap M1.1): claim 'model_containment'.
%   g = ddma.model_guarantee(S) for a map S from ddma.fit (TAC 2024, Thm. 2) or
%   ddma.bd_fit / ddma.growth_map (thesis Ch. 3, by approach);
%   g = ddma.model_guarantee('msm', d_lo, d_hi, signs) for the pointwise minimal
%   simulating map of ddma.msm_bounds (TAC 2024, Thm. 1); for a model of the M1.2 contract,
%   ddma.msm_dynamics gives the latter and ddma.box_dynamics an unproven containment.
%   The given assumptions are used unless S.assumption_records (a cell of ddma.assumption
%   records, e.g. from ddma.estimated_bounds_assumptions) is set. A monotone map with a sign
%   other than +1 also cites the change of variables of R-0019 (thesis Sec. 2.4). Theory
%   register IDs: R-0023 (TAC Thm. 1), R-0024 (TAC Thm. 2). The successor box of a
%   ddma.linear_system is exact: the image of a box under an affine map is the hull of the
%   vertex images (Belta et al. 2017, App. A.3, Eq. (A.4)), so each coordinate's range is
%   centre +- |coefficients| * radii [elementary]. Python: model.guarantee.
TAC = 'makdesi2024datadriven'; THESIS = 'makdesi2023thesis';
is_msm = isstruct(S) && isfield(S, 'successor_box') && isfield(S, 'msm_dynamics');
if isstruct(S) && isfield(S, 'successor_box') && ~is_msm
    % a user model of the M1.2 contract (ddma.box_dynamics): nothing known about it
    name = 'user'; if isfield(S, 'model'), name = S.model; end
    A = {}; if isfield(S, 'assumption_records'), A = S.assumption_records; end
    if isfield(S, 'class') && strcmp(S.class, 'LinearSystem')
        g = ddma.guarantee(ddma.claim('model_containment'), 'assumptions', A, ...
            'sources', {ddma.citation('belta2017formal', 'App. A.3, Eq. (A.4)')}, 'note', ...
            ['successor box of a linear system over a box: the image of a box under an ' ...
             'affine map is the hull of the vertex images, so each coordinate ranges over ' ...
             'centre +- |A| r_x + |B| r_u + |E| r_w [elementary; degenerate or unbounded ' ...
             'boxes by the same coordinate-wise argument]; rounding is not directed']);
        return
    end
    g = ddma.guarantee(ddma.claim('model_containment'), 'assumptions', A, ...
        'status', 'new_unproven', 'note', ['user model ' name ': ddma does not know why ' ...
        'its successor sets contain every true successor']);
    return
end
signs = []; ids = {};
if isstruct(S), S = ddma.internal.renamed_fields(S); end
if is_msm   % ddma.msm_dynamics
    A = {mono(S.signs), dist(S.w_lo, S.w_hi)};
    src = ddma.citation(TAC, 'Thm. 1'); signs = S.signs; ids = {'R-0023'};
elseif ischar(S) && strcmp(S, 'msm')
    A = {mono(varargin{3}), dist(varargin{1}, varargin{2})};
    src = ddma.citation(TAC, 'Thm. 1'); signs = varargin{3}; ids = {'R-0023'};
elseif isfield(S, 'method')
    A = {ddma.assumption('jacobian_bounds', 'statement', ...
            ['J_lo <= df/dz <= J_hi on the partitioned box and ' ...
             'between it and every data point'], ...
            'parameters', struct('J_lo', S.J_lo, 'J_hi', S.J_hi)), dist(S.w_lo, S.w_hi)};
    nz = numel(S.edges);
    if isfield(S, 'features') && ~isempty(S.features) && ...
            ~all(cellfun(@(f) isequal(sort(f(:)'), 1:nz), S.features))
        A{end + 1} = ddma.assumption('sparsity', 'statement', ...
            'output i of f depends only on the coordinates features{i}');
    end
    src = ddma.citation(THESIS, ddma.internal.bdm_source(S.method));
else
    A = {mono(S.signs), dist(S.w_lo, S.w_hi)};
    src = ddma.citation(TAC, 'Thm. 2'); signs = S.signs; ids = {'R-0024'};
end
if isstruct(S) && isfield(S, 'assumption_records')
    A = S.assumption_records; ids = {};  % R-0023/R-0024 need the model's own assumptions
end
src = {src}; note = '';
if any(signs(:) ~= 1)
    src{end + 1} = ddma.citation(THESIS, 'Sec. 2.4');
    note = ddma.internal.sign_flips_note(); ids{end + 1} = 'R-0019';
end
g = ddma.guarantee(ddma.claim('model_containment'), 'assumptions', A, 'sources', src, ...
    'note', note, 'results', ids);
end

function a = mono(signs)
a = ddma.assumption('monotone', 'statement', ...
    'f is monotone in z with the sign pattern ''signs''', 'parameters', struct('signs', signs));
end

function a = dist(lo, hi)
a = ddma.assumption('disturbance_bounds', 'statement', 'w in W = [w_lo, w_hi] at every step', ...
    'parameters', struct('w_lo', lo, 'w_hi', hi));
end
