function rc_check_plant(T)
%RC_CHECK_PLANT A discrete-time ddma.linear_system without feedthrough (internal; Python
%   reduced_control._check_plant).
if ~(isstruct(T) && isfield(T, 'class') && strcmp(T.class, 'LinearSystem'))
    error('ddma:reduced_control', 'the plant must be a ddma.linear_system');
end
if ~strcmp(T.time.type, 'discrete_time')
    error('ddma:reduced_control', 'the plant must be in discrete time (sample it first)');
end
if any(T.D(:))
    error('ddma:reduced_control', 'the plant must have no feedthrough (D = 0)');
end
end
