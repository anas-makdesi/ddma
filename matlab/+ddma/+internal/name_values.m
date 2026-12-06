function o = name_values(o, args)
%NAME_VALUES Fill the fields of the defaults struct o from name-value pairs (internal).
if mod(numel(args), 2), error('ddma:args', 'arguments must be name-value pairs'); end
for k = 1:2:numel(args)
    if ~isfield(o, args{k}), error('ddma:args', 'unknown option ''%s''', args{k}); end
    o.(args{k}) = args{k + 1};
end
end
