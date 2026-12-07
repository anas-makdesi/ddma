function g = ltl_nnf(f)
%LTL_NNF Negation normal form of an LTL formula (roadmap MS.1).
%   g = ddma.ltl_nnf(f), f from ddma.ltl_parse (or text). Negation is pushed to the
%   propositions with the rules of baier2008principles, Sec. 5.1.5 (release positive normal
%   form, Def. 5.23): double negation, De Morgan, !X a = X !a, !F a = G !a, !G a = F !a,
%   !(a U b) = !a R !b, !(a R b) = !a U !b, !(a W b) = (a & !b) U (!a & !b); with
%   a M b = b U (a & b) (duretlutz2026spot, App. A), !(a M b) = !b R (!a | !b).
%   Implication, equivalence and xor are expanded. Same as the Python Formula.nnf.
if ischar(f), f = ddma.ltl_parse(f); end
g = nnf(f, false);
end

function g = nnf(f, negate)
a = f.args;
switch f.op
    case 'true'
        if negate, g = leaf('false'); else, g = f; end
    case 'false'
        if negate, g = leaf('true'); else, g = f; end
    case 'ap'
        if negate, g = node('not', {f}); else, g = f; end
    case 'not'
        g = nnf(a{1}, ~negate);
    case {'X', 'F', 'G'}
        op = f.op;
        if negate
            op = struct('X', 'X', 'F', 'G', 'G', 'F'); op = op.(f.op);
        end
        g = node(op, {nnf(a{1}, negate)});
    case {'and', 'or'}
        op = f.op;
        if negate
            if strcmp(op, 'and'), op = 'or'; else, op = 'and'; end
        end
        g = node(op, {nnf(a{1}, negate), nnf(a{2}, negate)});
    case 'implies'
        g = nnf(node('or', {node('not', {a{1}}), a{2}}), negate);
    case 'equiv'
        e = node('or', {node('and', {a{1}, a{2}}), ...
            node('and', {node('not', {a{1}}), node('not', {a{2}})})});
        g = nnf(e, negate);
    case 'xor'
        g = nnf(node('equiv', a), ~negate);
    otherwise   % U R W M
        if ~negate
            g = node(f.op, {nnf(a{1}, false), nnf(a{2}, false)});
            return
        end
        switch f.op
            case 'U'
                g = node('R', {nnf(a{1}, true), nnf(a{2}, true)});
            case 'R'
                g = node('U', {nnf(a{1}, true), nnf(a{2}, true)});
            case 'W'
                g = node('U', {node('and', {nnf(a{1}, false), nnf(a{2}, true)}), ...
                    node('and', {nnf(a{1}, true), nnf(a{2}, true)})});
            case 'M'
                g = node('R', {nnf(a{2}, true), node('or', {nnf(a{1}, true), nnf(a{2}, true)})});
        end
end
end

function f = leaf(op)
f = struct('op', op, 'name', ''); f.args = {};
end

function f = node(op, args)
f = struct('op', op, 'name', ''); f.args = args;
end
