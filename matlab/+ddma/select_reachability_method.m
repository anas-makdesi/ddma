function m = select_reachability_method(continuous, varargin)
%SELECT_REACHABILITY_METHOD The method TIRA's hub function picks (Meyer et al. 2019, Algorithm 1).
%   m = ddma.select_reachability_method(continuous, 'contraction', false, 'jacobian_bounds',
%   false): in continuous time 'growth_bound' if a contraction matrix is given (Assumption
%   3), else 'ct_mixed_monotone' if Jacobian bounds are given (Assumption 5), else
%   'sampled_data_sampling'; in discrete time 'dt_mixed_monotone' (Assumption 10; an error
%   without bounds). Python ddma.interval_reachability.select_method.
o = ddma.internal.name_values(struct('contraction', false, 'jacobian_bounds', false), varargin);
if continuous
    if o.contraction, m = 'growth_bound';
    elseif o.jacobian_bounds, m = 'ct_mixed_monotone';
    else, m = 'sampled_data_sampling'; end
    return
end
if o.jacobian_bounds, m = 'dt_mixed_monotone'; return, end
error('ddma:select_reachability_method', 'discrete time needs Jacobian bounds (Assumption 10)');
end
