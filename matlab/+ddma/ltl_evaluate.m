function v = ltl_evaluate(f, valuation)
%LTL_EVALUATE Value of a Boolean formula under a total valuation (roadmap MS.1).
%   v = ddma.ltl_evaluate(f, valuation): valuation is a cell array of the proposition names
%   that are true; every other proposition is false. f must have no temporal operator.
%   Same as the Python Formula.evaluate.
if ischar(f), f = ddma.ltl_parse(f); end
if ~ddma.internal.ltl_is_boolean(f)
    error('ddma:ltl_evaluate', 'only Boolean formulas can be evaluated');
end
v = ev(f, valuation);
end

function v = ev(f, val)
switch f.op
    case 'true', v = true;
    case 'false', v = false;
    case 'ap', v = any(strcmp(f.name, val));
    case 'not', v = ~ev(f.args{1}, val);
    otherwise
        x = ev(f.args{1}, val); y = ev(f.args{2}, val);
        switch f.op
            case 'and', v = x && y;
            case 'or', v = x || y;
            case 'implies', v = ~x || y;
            case 'equiv', v = x == y;
            case 'xor', v = x ~= y;
        end
end
end
