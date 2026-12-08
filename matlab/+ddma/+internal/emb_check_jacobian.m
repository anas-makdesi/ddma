function jacobian = emb_check_jacobian(jacobian)
%EMB_CHECK_JACOBIAN A Jacobian handle, or constant bounds {J_lo, J_hi} (internal).
if iscell(jacobian)
    if numel(jacobian) ~= 2
        error('ddma:inclusion', 'constant Jacobian bounds are a pair {J_lo, J_hi}');
    end
    jacobian = {double(jacobian{1}), double(jacobian{2})};
    if ~isequal(size(jacobian{1}), size(jacobian{2})) || any(jacobian{1}(:) > jacobian{2}(:))
        error('ddma:inclusion', 'Jacobian bounds need J_lo <= J_hi of one size');
    end
elseif ~isa(jacobian, 'function_handle')
    error('ddma:inclusion', 'the Jacobian must be a function handle or a pair {J_lo, J_hi}');
end
end
