function run_benchmark_tests()
%RUN_BENCHMARK_TESTS The MATLAB benchmark entries equal the Python ones (reference_benchmarks.mat).
%   Run from the matlab/ folder:  addpath tests; run_benchmark_tests
%   Regenerate the reference with  python matlab/tests/make_reference_benchmarks.py
here = fileparts(mfilename('fullpath'));
R = load(fullfile(here, 'reference_benchmarks.mat'));
nfail = 0;
ids = ddma.benchmarks.ids();
nfail = nfail + check(isequal(ids(:), reshape(cellstr(R.ids), [], 1)), 'same entries as Python');
nfail = nfail + check(isequal(ddma.benchmarks.ids('linear'), ...
    {'dcdc_boost', 'thermal_two_zone'}), 'ids by tag');
for k = 1:numel(ids)
    b = ddma.benchmarks.entry(ids{k});
    r = R.(ids{k});
    s = b.system;
    switch s.time.type
        case 'static_map', v = s.evaluate(r.U, r.W); tname = 'map'; n_r = s.n_r;
        case 'continuous_time', v = s.rhs(r.X, r.U, r.W); tname = 'continuous'; n_r = s.n_x;
        otherwise, v = s.step(r.X, r.U, r.W); tname = 'discrete'; n_r = s.n_x;
    end
    ok = isequal(size(v), size(r.value)) && max(abs(v(:) - r.value(:))) <= 1e-12 * max(1, max(abs(r.value(:))));
    nfail = nfail + check(ok, [ids{k} ': dynamics']);
    if isfield(r, 'known')
        g = s.known_part(r.X, r.U);
        nfail = nfail + check(max(abs(g(:) - r.known(:))) <= 1e-12, [ids{k} ': known part']);
    end
    meta = isequal([s.n_x, s.n_u, s.n_w, n_r], r.n) && strcmp(tname, r.time) ...
        && strcmp(b.source.key, r.key) && strcmp(b.source.location, r.location) ...
        && strcmp(b.status, r.status) && isequal(sort(b.tags(:)), sort(reshape(cellstr(r.tags), [], 1))) ...
        && strcmp(b.spec.kind, r.spec_kind) && strcmp(b.noise.kind, r.noise_kind);
    nfail = nfail + check(meta, [ids{k} ': dimensions, source, tags, kinds']);
    nfail = nfail + check(same_sets(b.sets, r.sets) && same_sets(b.spec.sets, r.spec_sets), ...
        [ids{k} ': sets']);
    if isfield(s, 'state_space')
        nfail = nfail + check(same_set(b.sets.X, s.state_space) && same_set(b.sets.U, s.input_space), ...
            [ids{k} ': sets X, U are the system''s']);
    else
        nfail = nfail + check(same_set(b.sets.Z, s.domain), [ids{k} ': set Z is the map''s domain']);
    end
    nv = ddma.benchmarks.noise_view(s);
    nfail = nfail + check(strcmp(b.noise.kind, nv.kind), ...
        [ids{k} ': noise is a view of the system']);
    if strcmp(tname, 'discrete')
        xs = ddma.benchmarks.simulate(b, r.X(1, :), r.U(1:3, :), r.W(1:3, :));
        nfail = nfail + check(size(xs, 1) == 4 && max(abs(xs(2, :) - r.value(1, :))) <= 1e-12, ...
            [ids{k} ': simulate']);
    end
end
% deprecated factory: returns the core struct and warns (roadmap M1.5)
lastwarn('');
s = ddma.benchmarks.make_system(@(X, U, W) 0.5 * X + U, 'discrete', 1, 1, 0, 'tau', 0.1);
[~, wid] = lastwarn();  % the deprecation warning is printed once here (expected)
nfail = nfail + check(strcmp(s.class, 'DiscreteTimeSystem') && isequal(s.time.period, 0.1) ...
    && isequal(s.step(2, 1), 2) && strcmp(wid, 'ddma:benchmarks:deprecated'), ...
    'make_system returns a core struct and warns');
w0 = warning('off', 'ddma:benchmarks:deprecated');
m = ddma.benchmarks.make_system(@(X, Z, W) Z(:, 1) + W, 'map', 0, 2, 1, ...
    'disturbance', ddma.box(-1, 1));
warning(w0);
nfail = nfail + check(strcmp(m.class, 'SetValuedMap') && isequal(m.evaluate([1 2], 0.5), 1.5) ...
    && m.n_r == 1 && strcmp(getfield(ddma.benchmarks.noise_view(m), 'kind'), 'bounded'), ...
    'make_system map gives a set_valued_map');
try
    ddma.benchmarks.entry('nope');
    nfail = nfail + check(false, 'unknown id raises');
catch
    nfail = nfail + check(true, 'unknown id raises');
end
% union of sets (C2 maze obstacles): membership in some member, hull of the hulls
U = ddma.union_set({ddma.box([0 0], [1 1]), ddma.box([2 0], [3 1])});
h = U.box_hull();
nfail = nfail + check(isequal(U.contains([0.5 0.5; 1.5 0.5; 3 1]), [true; false; true]) ...
    && isequal(h.lo, [0 0]) && isequal(h.hi, [3 1]) && U.dim == 2, 'union_set');
maze = ddma.benchmarks.entry('vehicle_patrol_reissig');
nfail = nfail + check(numel(maze.spec.sets.avoid.members) == 15 ...
    && ~maze.spec.sets.avoid.contains([0.4 0.4 0]) && maze.spec.sets.avoid.contains([1.1 4 2]), ...
    'maze obstacles');
if nfail, error('%d benchmark test(s) failed', nfail); end
fprintf('all benchmark tests passed\n');
end

function ok = same_sets(S, R)
f = fieldnames(S);
if isempty(f), ok = isequal(fieldnames(R), {'none'}); return; end
ok = isequal(sort(f), sort(fieldnames(R)));
for k = 1:numel(f)
    if ~ok, return; end
    if isfield(S.(f{k}), 'points')
        ok = isfield(R.(f{k}), 'points') && isequal(S.(f{k}).points, R.(f{k}).points);
    elseif strcmp(S.(f{k}).type, 'union')
        ok = isfield(R.(f{k}), 'members_lo') && same_union(S.(f{k}), R.(f{k}));
    else
        ok = isequal(S.(f{k}).lo, R.(f{k}).lo) && isequal(S.(f{k}).hi, R.(f{k}).hi);
    end
end
end

function ok = same_union(S, R)
m = S.members;
ok = numel(m) == size(R.members_lo, 1);
for j = 1:numel(m)
    if ~ok, return; end
    ok = isequal(m{j}.lo, R.members_lo(j, :)) && isequal(m{j}.hi, R.members_hi(j, :));
end
end

function ok = same_set(A, B)
if isfield(A, 'points')
    ok = isfield(B, 'points') && isequal(A.points, B.points);
else
    ok = isfield(B, 'lo') && isequal(A.lo, B.lo) && isequal(A.hi, B.hi);
end
end

function f = check(ok, name)
if ok, fprintf('  ok    %s\n', name); f = 0; else, fprintf('  FAIL  %s\n', name); f = 1; end
end
