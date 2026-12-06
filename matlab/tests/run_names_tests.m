function run_names_tests()
%RUN_NAMES_TESTS Struct fields follow the notation table (roadmap M1.6), old names deprecated.
%   New: w_lo, w_hi (before d_lo, d_hi), J_lo, J_hi (before g_lo, g_hi), R (before Y, in
%   ddma.msm_dynamics). ddma writes both names; a struct with only the old names, or with an
%   edited old field, still works and warns 'ddma:deprecated'. Run from the matlab/ folder:
%   addpath tests; run_names_tests
nfail = 0;
Z = [0 0; 0.5 0.5; 1 1; 0.2 0.8; 0.8 0.2]; Y = 0.5 * Z(:, 1) + 0.3 * Z(:, 2);
edges = {linspace(0, 1, 3)', linspace(0, 1, 3)'};
S = ddma.fit(Z, Y, edges, -0.01, 0.02);
nfail = nfail + check(isequal(S.w_lo, -0.01) && isequal(S.w_hi, 0.02) && ...
    isequal(S.d_lo, S.w_lo) && isequal(S.d_hi, S.w_hi), 'fit: w_lo, w_hi and the old names');
B = ddma.bd_fit(Z, Y, edges, [0 0], [1 1], -0.01, 0.02, 'growth');
nfail = nfail + check(isequal(B.J_lo, [0 0]) && isequal(B.J_hi, [1 1]) && ...
    isequal(B.g_lo, B.J_lo) && isequal(B.w_lo, B.d_lo) && isequal(B.raw{1}.w_lo, -0.01), ...
    'bd_fit: J_lo, J_hi, w_lo, w_hi and the old names');
D = ddma.msm_dynamics(Z, Y, -0.01, 0.02);
nfail = nfail + check(isequal(D.R, Y) && isequal(D.Y, D.R) && isequal(D.w_hi, 0.02), ...
    'msm_dynamics: R, w_lo, w_hi and the old names');
M = ddma.monitor([0 0], [inf inf], -0.01, 0.02);
nfail = nfail + check(isequal(M.w_lo, -0.01) && isequal(M.d_hi, 0.02), 'monitor: both names');

% a struct of the old form (only d_lo, d_hi): same bounds, with a warning
old = rmfield(S, {'w_lo', 'w_hi'});
[lo1, hi1] = ddma.f_bounds(S, [0.3 0.3]);
[w, lo2, hi2] = warns(@() f_bounds2(old, [0.3 0.3]));
nfail = nfail + check(w && isequal(lo1, lo2) && isequal(hi1, hi2), ...
    'old-form map: same bounds, warns');
% an edited old field: the new name wins, with a warning
ed = S; ed.d_lo = -5;
[w, lo3] = warns(@() f_bounds2(ed, [0.3 0.3]));
nfail = nfail + check(w && isequal(lo3, lo1), 'edited old field: new name wins, warns');
% widening keeps both names of the monitor equal
M = ddma.monitor_monotone([1 1], 0, 0, struct('on_violation', 'widen'));
M = ddma.monitor_add(M, [0 0; 1 1], [0; 1]);
M = ddma.monitor_check(M, [0.5 0.5], 3);
nfail = nfail + check(M.w_hi > 0 && isequal(M.d_lo, M.w_lo) && isequal(M.d_hi, M.w_hi), ...
    'monitor widen keeps the old names equal');
Mo = rmfield(M, {'w_lo', 'w_hi'});
[w, s] = warns(@() ddma.monitor_report(Mo));
nfail = nfail + check(w && ischar(s), 'old-form monitor works, warns');
% warned once per session
ddma.internal.renamed_fields('reset');
[w1] = warns(@() f_bounds2(old, [0.3 0.3]));
lastwarn(''); f_bounds2(old, [0.3 0.3]); [~, id] = lastwarn();
nfail = nfail + check(w1 && ~strcmp(id, 'ddma:deprecated'), 'old name warns once');
% no warning on the normal path: the deprecation warning is an error here
ddma.internal.renamed_fields('reset');
s = warning('error', 'ddma:deprecated');
try
    ddma.model_guarantee(S); ddma.f_bounds(S, [0.3 0.3]); ddma.fit_update(S, Z, Y);
    ddma.as_abstraction(ddma.abstraction(edges(1), edges(2), S), S);
    Mn = ddma.monitor_for_model(S, Z, Y); ddma.monitor_report(Mn);
    ok = true;
catch
    ok = false;
end
warning(s);
nfail = nfail + check(ok, 'no deprecation warning on new structs');
if nfail, error('%d names test(s) failed', nfail); end
fprintf('all names tests passed\n');
end

function [lo, hi] = f_bounds2(S, z)
[lo, hi] = ddma.f_bounds(S, z);
end

function varargout = warns(f)
ddma.internal.renamed_fields('reset');
lastwarn('');
[varargout{2:nargout}] = f();   % the warning is printed (disabled warnings set no lastwarn)
[~, id] = lastwarn();
varargout{1} = strcmp(id, 'ddma:deprecated');
end

function f = check(ok, name)
if ok, fprintf('  ok    %s\n', name); f = 0; else, fprintf('  FAIL  %s\n', name); f = 1; end
end
