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
    v = s.dynamics(r.X, r.U, r.W);
    ok = isequal(size(v), size(r.value)) && max(abs(v(:) - r.value(:))) <= 1e-12 * max(1, max(abs(r.value(:))));
    nfail = nfail + check(ok, [ids{k} ': dynamics']);
    if isfield(r, 'known')
        g = s.known_part(r.X, r.U);
        nfail = nfail + check(max(abs(g(:) - r.known(:))) <= 1e-12, [ids{k} ': known part']);
    end
    meta = isequal([s.n_x, s.n_u, s.n_w, s.n_r], r.n) && strcmp(s.time, r.time) ...
        && strcmp(b.source.key, r.key) && strcmp(b.source.location, r.location) ...
        && strcmp(b.status, r.status) && isequal(sort(b.tags(:)), sort(reshape(cellstr(r.tags), [], 1))) ...
        && strcmp(b.spec.kind, r.spec_kind) && strcmp(b.noise.kind, r.noise_kind);
    nfail = nfail + check(meta, [ids{k} ': dimensions, source, tags, kinds']);
    nfail = nfail + check(same_sets(b.sets, r.sets) && same_sets(b.spec.sets, r.spec_sets), ...
        [ids{k} ': sets']);
    if strcmp(s.time, 'discrete')
        xs = ddma.benchmarks.simulate(b, r.X(1, :), r.U(1:3, :), r.W(1:3, :));
        nfail = nfail + check(size(xs, 1) == 4 && max(abs(xs(2, :) - r.value(1, :))) <= 1e-12, ...
            [ids{k} ': simulate']);
    end
end
try
    ddma.benchmarks.entry('nope');
    nfail = nfail + check(false, 'unknown id raises');
catch
    nfail = nfail + check(true, 'unknown id raises');
end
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
    else
        ok = isequal(S.(f{k}).lo, R.(f{k}).lo) && isequal(S.(f{k}).hi, R.(f{k}).hi);
    end
end
end

function f = check(ok, name)
if ok, fprintf('  ok    %s\n', name); f = 0; else, fprintf('  FAIL  %s\n', name); f = 1; end
end
