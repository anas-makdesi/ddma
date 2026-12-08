function bt_check_plain(T)
%BT_CHECK_PLAIN Refuse what balanced truncation does not support yet (internal).
%   As Python ddma.reduction._check_plain: a ddma.linear_system with no disturbance input,
%   no affine term, at least one input, its own output y = C x + D u and no measurement
%   noise.
if ~(isstruct(T) && isfield(T, 'class') && strcmp(T.class, 'LinearSystem'))
    error('ddma:balanced_truncation', 'balanced truncation needs a ddma.linear_system');
end
if T.n_w > 0
    error('ddma:balanced_truncation', 'a disturbance input (E w) is not supported yet');
end
if any(T.c(:))
    error('ddma:balanced_truncation', 'an affine term c is not supported yet');
end
if size(T.B, 2) == 0, error('ddma:balanced_truncation', 'the system has no input'); end
if ~any(strcmp(T.output_name, {'identity_output', 'linear_output', ...
        'linear_output_with_feedthrough'}))
    error('ddma:balanced_truncation', ['the system has its own output map; balanced ' ...
        'truncation needs y = C x + D u']);
end
if ~isempty(T.measurement_noise)
    error('ddma:balanced_truncation', 'measurement noise is not supported yet');
end
end
