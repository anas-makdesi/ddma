function b = dcdc_boost()
%DCDC_BOOST C1: switched boost DC-DC converter (Girard, Pola, Tabuada, Sec. 5.1).
%   Same entry as Python's ddma.benchmarks.get('dcdc_boost'): x' = A_p x + b in the rescaled
%   state (i_l, 5 v_c); the input is the mode p in {1, 2} (a finite set).
XC = 70; XL = 3; RC = 0.005; RL = 0.05; R0 = 1; VS = 1; TAU = 0.5;
S = diag([1 5]);
A1 = S * [-RL / XL, 0; 0, -1 / XC / (R0 + RC)] / S;
A2 = S * [-(RL + R0 * RC / (R0 + RC)) / XL, -R0 / (R0 + RC) / XL; ...
    R0 / (R0 + RC) / XC, -1 / XC / (R0 + RC)] / S;
bv = (S * [VS / XL; 0])';
f = @(X, U, W) boost_field(X, U, A1, A2, bv);
B = @ddma.benchmarks.box;
safe = B([1.3 5.7], [1.7 5.8]);
b.id = 'dcdc_boost';
b.catalogue_id = 'C1';
b.title = 'Switched boost DC-DC converter';
b.system = ddma.continuous_time_system(f, safe, ddma.benchmarks.finite_set([1; 2]), ...
    'state_names', {'i_l', '5 v_c'}, 'input_names', {'mode'});
b.sets = struct('X', safe, 'U', ddma.benchmarks.finite_set([1; 2]));
b.noise = ddma.benchmarks.noise_view(b.system);
b.spec = struct('kind', 'safety', 'sets', struct('safe', safe), 'formula', '', 'description', ...
    ['keep the state in [1.3, 1.7] x [5.7, 5.8] (rescaled coordinates); the guarantee for ' ...
    'the switched system is this set enlarged by the precision epsilon']);
b.tags = {'continuous_time', 'incrementally_stable', 'linear', 'switched'};
b.source = struct('key', 'girard2010approximately', 'location', 'Section 5.1, unnumbered equations', ...
    'notes', ['read in arXiv 0807.5022; also [rungger2016scots], [calbert2024dionysos], ' ...
    '[kazemi2024datadriven] with other sets']);
b.setup = struct('parameters', struct('x_c', XC, 'x_l', XL, 'r_c', RC, 'r_l', RL, 'r_0', R0, ...
    'v_s', VS), 'tau', TAU, 'lyapunov_M', [1.0224 0.0084; 0.0084 1.0031], ...
    'eta_bound', 'eta <= epsilon / 145');
b.reported = struct('kappa', 0.014, 'states_eta_1_over_4000_sqrt2', 642001);
b.status = 'verified';
b.notes = {'Read in the arXiv version 0807.5022 of the paper, not the TAC version.', ...
    'The state set X is the safe set; the paper states no larger domain.', ...
    ['The paper does not say in which coordinates the safe set is given; the values ' ...
    '5.7 to 5.8 fit 5 v_c (the mode-2 equilibrium has v_c near 0.95), not v_c.'], ...
    ['Kazemi et al. [kazemi2024datadriven] use a reach-and-stay variant on ' ...
    'X = [0.65, 1.65] x [4.95, 5.95] (not part of this entry).']};
end

function dx = boost_field(X, U, A1, A2, bv)
% A_p x + b, one mode p in {1, 2} per row of U.
m = U(:, 1);
if ~all(m == 1 | m == 2), error('ddma:benchmarks:mode', 'the mode u must be 1 or 2'); end
dx = (m == 2) .* (X * A2') + (m == 1) .* (X * A1') + bv;
end
