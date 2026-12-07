function tf = ltl_is_boolean(f)
%LTL_IS_BOOLEAN Whether the formula has no temporal operator.
tf = any(strcmp(f.op, {'true', 'false', 'ap', 'not', 'and', 'or', 'implies', 'equiv', 'xor'}));
for k = 1:numel(f.args), tf = tf && ddma.internal.ltl_is_boolean(f.args{k}); end
end
