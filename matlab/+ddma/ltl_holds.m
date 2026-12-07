function v = ltl_holds(f, literals)
%LTL_HOLDS Conservative value of a Boolean formula on a set of true literals (MS.1).
%   v = ddma.ltl_holds(f, literals): f is put in negation normal form (ddma.ltl_nnf) and
%   read as a positive formula over the literals 'a' and '!a', which are independent: a
%   literal not in the cell array literals is false. If v is true, f holds for every total
%   valuation that makes the given literals true (elementary; Specifications page of the
%   docs). Same as the Python Formula.nnf().holds(literals).
if ischar(f), f = ddma.ltl_parse(f); end
if ~ddma.internal.ltl_is_boolean(f)
    error('ddma:ltl_holds', 'only Boolean formulas can be evaluated');
end
v = hold_nnf(ddma.ltl_nnf(f), literals);
end

function v = hold_nnf(f, lits)
switch f.op
    case 'true', v = true;
    case 'false', v = false;
    case 'ap', v = any(strcmp(f.name, lits));
    case 'not', v = any(strcmp(['!' f.args{1}.name], lits));
    case 'and', v = hold_nnf(f.args{1}, lits) && hold_nnf(f.args{2}, lits);
    case 'or', v = hold_nnf(f.args{1}, lits) || hold_nnf(f.args{2}, lits);
end
end
