function tf = ltl_is_nnf(f)
%LTL_IS_NNF Whether negation only stands before propositions and -> <-> xor are absent.
switch f.op
    case 'not', tf = strcmp(f.args{1}.op, 'ap');
    case {'implies', 'equiv', 'xor'}, tf = false;
    otherwise
        tf = true;
        for k = 1:numel(f.args), tf = tf && ddma.internal.ltl_is_nnf(f.args{k}); end
end
end
