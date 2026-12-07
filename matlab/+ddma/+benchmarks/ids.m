function out = ids(tag)
%IDS IDs of the benchmark entries, or of those carrying TAG (sorted cell array).
%   ddma.benchmarks.ids()            % all entries
%   ddma.benchmarks.ids('monotone')  % entries tagged 'monotone'
%   Same entries as Python's ddma.benchmarks.ids.
out = {'acc2d_l4dc', 'acc3d_adhs', 'acc3d_tac', 'acc_force_ifac', 'dcdc_boost', 'lorenz_tac', ...
    'lotka_volterra_2d', 'lotka_volterra_2d_euler', 'nonlinear_chain_10d', ...
    'nonlinear_chain_10d_open', 'scalar_map_tac', 'scalar_map_thesis', ...
    'thermal_two_zone', 'unicycle_mpc_online', 'unicycle_mpc_safe', 'vehicle3d_ct_saoud', ...
    'vehicle_ct_saoud', 'vehicle_patrol_reissig', 'vehicle_reach_ajeleye', ...
    'vehicle_reach_course', 'vehicle_reach_kazemi'};
if nargin > 0
    keep = false(size(out));
    for k = 1:numel(out)
        b = ddma.benchmarks.entry(out{k});
        keep(k) = any(strcmp(b.tags, tag));
    end
    out = out(keep);
end
end
